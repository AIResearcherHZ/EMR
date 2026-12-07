"""Geometric initializer of App. C (Eqs. 5-9): ``q^init = (t^init, omega^init, theta^init)``.

Closed form, once per frame, from the human skeleton alone (no optimizer inside, except in
the optional ``thumb_mode="lstsq"``, the per-frame App. C least squares the Eq. 8 map replaces):

* Eq. 5, flexion of index..pinky: at every hinge between adjacent bones ``(k, l)`` of a
  finger, the palm segment ``g_0 -> g_MCP`` being the first bone,
  ``theta_j = flexion_sign * arccos(e^H_k . e^H_l)`` at the PIP (proximal, middle) and DIP
  (middle, distal). At the MCP (palm segment, proximal) see "MCP reading" below.
* Eq. 6, abduction of index..pinky: signed spread of the proximal bone relative to the
  middle finger's, positive toward the thumb, applied as
  ``theta_AA = robot.abduction_sign[finger] * angle`` (see "MCP reading").
* Eq. 7, wrist rotation: ``R^init = W^H (W^R)^T``, ``omega^init = log R^init``, with
  ``W^R`` built once from the robot rest palm points (``RobotHand.rest_palm_frame``, the same
  construction as ``HumanHandSequence.palm_frame``). ``omega`` is kept continuous over
  time by choosing, every frame, the axis-angle representative nearest the previous one.
* Eq. 8, thumb: ``theta_thumb = A x + b`` (:mod:`extreme_motion_retargeting.tasks.dexterous.thumb_map`).
* Eq. 9, translation: ``t^init = mean_i g_TIP_i - R^init mean_i a_i(theta^init)`` with
  ``a_i`` the robot pad apex in the wrist frame.

MCP reading (``mcp_mode``). App. C states Eq. 5 as the full 3-D angle ``arccos(e_k . e_l)``
at every hinge, and then says "The component Eq. 5 discards is the spread in the palm
plane", which Eq. 6 assigns to the abduction hinge. At the PIP and DIP (pure hinges whose
axes are orthogonal to both links, as on SHARPA) the full angle *is* the hinge angle. At the
MCP the full angle between the palm segment and the proximal bone does not discard the
in-plane spread: it contains (a) the finger's spread, which Eq. 6 then also assigns to
MCP_AA (a double count), and (b) the fixed in-plane angle ``beta`` between the palm segment
``g_0 -> g_MCP`` and the straight finger (SHARPA's own straight fingers: 17.5 / 5.8 / 6.4 /
19.8 deg index..pinky), and, being an ``arccos >= 0``, it cannot represent hyperextension.

ASSUMPTION (default ``mcp_mode="decomposed"``): following the App. C sentence, the MCP
copy decomposes the proximal bone direction in the human palm frame ``W^H = [f, a, n]``
(palmar normal ``p = +n`` for a right hand, ``-n`` for a left hand) into a flexion part and
a spread part:

* Eq. 5 at the MCP: ``theta_MCP_FE = flexion_sign * (phi(e_prox) - phi(e_palm))`` with the
  sagittal angle ``phi(e) = atan2(e . p, e . f)`` (positive toward the palm). The in-plane
  (``a``) component is discarded, the palm segment's own tilt out of the palm plane is
  subtracted, the sign is kept (hyperextension down to the MCP_FE lower limit), and the angle
  stays well defined past 90 deg of flexion.
* Eq. 6: ``angle_i = asin(e_prox,mid . a) - asin(e_prox,i . a)`` (positive toward the
  thumb, ``-a``). This is the lateral component of the proximal bone, which a flexion about
  an axis along ``a`` does not change (on SHARPA MCP_FE precedes MCP_AA, so a robot finger
  with MCP_AA ``alpha`` has ``e . a = sin(alpha)`` at every flexion). For a bone in the palm
  plane it equals the literal in-plane angle ``angle(Pi e_i, Pi e_mid)``; unlike the literal
  projection it stays well conditioned when the proximal bone approaches the palm normal
  (MCP flexion near 90 deg in a fist), where ``Pi e`` vanishes and the literal angle becomes
  arbitrary (it saturated the +/-20 deg MCP_AA limits on robot-generated fists).

For a robot whose MCP_FE axis (along ``a``) precedes MCP_AA, as on SHARPA, the decomposed
pair is the robot MCP configuration whose proximal link direction equals the human bone
direction (``e = cos(alpha) R_a(phi) f + sin(alpha) a``), i.e. the "direction-exact" copy
App. C asks of the initializer, whatever the human's own joint order (a human MCP that
abducts before it flexes leans laterally by ``asin(cos(phi) sin(alpha_H))``, and that is
what is copied). On robot-generated hands the decomposed reading recovers the robot's own
MCP_FE and MCP_AA up to the tilt between the knuckle-defined ``W`` and SHARPA's MCP axes:
~1.2 / 0.2 / 0.7 / 1.3 deg MCP_FE offsets (index..pinky) and < 4 deg spurious MCP_AA, at any
flexion (the literal reading: 17.5 / 5.8 / 6.4 / 19.8 deg at rest, up to ~75 deg spurious
MCP_AA in fists) (tested).
``mcp_mode="literal"`` keeps the literal text (full 3-D ``arccos`` at the MCP, in-plane
projection angle for Eq. 6).

Coupled and fused fingers (RP Hand). A flexion joint may be a follower of an actuated joint
``s``, ``q_j = p_j(theta_s)`` (a URDF mimic, or a polynomial coupling of the robot config:
``RobotHand.joint_coupling``). Each actuated column then takes the least-squares fit of the hinge
targets ``phi_j`` of every flexion joint it drives, ``min sum_j (p_j(theta_s) - phi_j)^2`` (closed
form for linear laws, Gauss-Newton from the linear part otherwise); an uncoupled joint keeps its
target unchanged (one hinge, ``p = identity``). A fused finger (``FingerConfig.segments ==
FUSED_SEGMENTS``: one rigid link from the PIP to the fingertip, no DIP) has two hinges: the MCP
and, at the PIP, ASSUMPTION: the angle between the human proximal bone and the human chord
PIP -> TIP (keypoints), the direction its rigid link copies. Both are read relative to the robot's
own geometry: each target is the human angle less the robot's reading of that hinge at
``theta = 0`` beyond its joint angle there (``fused_rest_bends``; RP Hand MCP 9-11 deg, PIP 5-10
deg). Unfused fingers keep the plain copy. Fingers without an abduction joint get no Eq. 6 term.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

from extreme_motion_retargeting.geometry.rotations import matrix_to_axis_angle
from extreme_motion_retargeting.human.hand import HumanHandSequence, palm_frames_from_keypoints
from extreme_motion_retargeting.human.regions import FINGER_KEYPOINTS, FINGERS, WRIST, distal_region, region_index
from extreme_motion_retargeting.robots.config import FUSED_SEGMENTS
from extreme_motion_retargeting.tasks.dexterous.thumb_map import (
    DEFAULT_BONE_WEIGHTS,
    DEFAULT_NORMAL_WEIGHT,
    ThumbAffineMap,
    default_thumb_map,
    solve_thumb_lstsq,
    thumb_features,
    thumb_joint_indices,
    thumb_joint_names,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from extreme_motion_retargeting.robots.hand_model import RobotHand

ThumbMode = Literal["affine", "lstsq"]
McpMode = Literal["decomposed", "literal"]
LONG_FINGERS: tuple[str, ...] = FINGERS[1:]
# Hinges of Eq. 5 as (bone k, bone l) offsets within a finger's 4 BONES (b = 0 is the palm
# segment wrist -> MCP), in the order of RobotConfig.fingers[f].flexion_joints
# (MCP_FE, PIP, DIP).
HINGE_BONES: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3))
FUSED_HINGE = len(HINGE_BONES)  # hinge index of a fused finger's PIP (proximal bone vs chord PIP -> TIP)
_SMALL_ANGLE = 1e-9


# --------------------------------------------------------------------------- closed-form pieces


def wrist_rotation(hand: HumanHandSequence, W_R: np.ndarray) -> np.ndarray:
    """Eq. 7: ``R^init[T, 3, 3] = W^H (W^R)^T`` with ``W^H`` from the hand keypoints."""
    W_H = palm_frames_from_keypoints(hand.keypoints)
    return W_H @ np.asarray(W_R, np.float64).T


def continuous_axis_angle(R: np.ndarray, omega_prev: np.ndarray | None = None) -> np.ndarray:
    """``omega[T, 3] = log R[T]``, each frame re-charted to the representative nearest the previous.

    A rotation by ``theta`` about ``u`` is also ``(theta + 2 pi k) u``; frame ``t`` takes the
    ``k`` closest to ``omega[t-1]`` (``omega_prev`` for the first frame, if given), the rule
    of :func:`extreme_motion_retargeting.geometry.rotations.axis_angle_nearest`. A (near-)identity rotation has the
    representatives ``2 pi k u`` for every axis ``u``; it takes ``u = ref / |ref|`` and the
    ``k`` nearest ``|ref|``, so a clip passing through the identity after full turns stays
    continuous.
    """
    w = matrix_to_axis_angle(torch.as_tensor(np.asarray(R, np.float64))).numpy().copy()
    ref = None if omega_prev is None else np.asarray(omega_prev, np.float64)
    for t in range(len(w)):
        if ref is not None:
            theta = np.linalg.norm(w[t])
            if theta > _SMALL_ANGLE:
                u = w[t] / theta
                k = np.round((u @ ref - theta) / (2.0 * np.pi))
                w[t] = u * (theta + 2.0 * np.pi * k)
            else:
                r = float(np.linalg.norm(ref))
                k = np.round(r / (2.0 * np.pi))
                if k != 0:
                    # Identity = 2 pi k u for any u; first-order exact (w[t] ~ 0 is dropped).
                    w[t] = (2.0 * np.pi * k / r) * ref
        ref = w[t]
    return w


def _palmar_sign(side: str) -> float:
    """``+1`` if ``n = f x a`` of the palm frame points out of the palm (right hand), else -1.

    ASSUMPTION: with ``f`` wrist -> middle knuckle and ``a`` index -> pinky knuckle, ``f x a``
    is the palmar normal of a right hand (checked on SHARPA, whose ``palm_normal`` is +n, and
    on the synthetic right hand, whose palm faces -z = +n) and the dorsal one of a left hand.
    """
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    return 1.0 if side == "right" else -1.0


def flexion_angles(
    bones: np.ndarray, W_H: np.ndarray | None = None, side: str = "right", mcp_mode: McpMode = "literal"
) -> np.ndarray:
    """Eq. 5 hinge angles ``[T, 4, 3]`` (index..pinky x MCP, PIP, DIP), radians.

    ``bones`` are the unit human bone directions ``[T, 20, 3]`` in ``BONES`` order. PIP and
    DIP (hinges ``(k, l)``) get ``arccos(e_k . e_l)`` (unsigned). The MCP gets, with
    ``mcp_mode="literal"``, the same ``arccos`` with the palm segment; with
    ``mcp_mode="decomposed"`` (needs the palm frames ``W_H[T, 3, 3]``) the signed sagittal
    angle difference ``phi(e_prox) - phi(e_palm)``, ``phi(e) = atan2(e . p, e . f)``,
    positive toward the palm (see the module docstring).
    """
    if mcp_mode not in ("decomposed", "literal"):
        raise ValueError(f"mcp_mode must be 'decomposed' or 'literal', got {mcp_mode!r}")
    bones = np.asarray(bones, np.float64)
    out = np.zeros((len(bones), len(LONG_FINGERS), len(HINGE_BONES)))
    for i, finger in enumerate(LONG_FINGERS):
        base = 4 * FINGERS.index(finger)
        for h, (k, l) in enumerate(HINGE_BONES):
            cos = np.sum(bones[:, base + k] * bones[:, base + l], axis=-1)
            out[:, i, h] = np.arccos(np.clip(cos, -1.0, 1.0))
    if mcp_mode == "decomposed":
        if W_H is None:
            raise ValueError("mcp_mode='decomposed' needs the palm frames W_H")
        W = np.asarray(W_H, np.float64)
        f, p = W[:, :, 0], _palmar_sign(side) * W[:, :, 2]

        def phi(e: np.ndarray) -> np.ndarray:
            return np.arctan2(np.sum(e * p, axis=-1), np.sum(e * f, axis=-1))

        for i, finger in enumerate(LONG_FINGERS):
            base = 4 * FINGERS.index(finger)
            out[:, i, 0] = phi(bones[:, base + 1]) - phi(bones[:, base])
    return out


def abduction_angles(bones: np.ndarray, W_H: np.ndarray, mcp_mode: McpMode = "literal") -> np.ndarray:
    """Eq. 6 angles ``[T, 4]`` (index..pinky), positive toward the thumb, radians.

    ``mcp_mode="literal"``: the palm plane has normal ``n = W^H[:, :, 2] = f x a``; ``Pi``
    removes the ``n`` component. With ``a`` pointing from the index to the pinky knuckle, the
    thumb side is ``-a`` and a positive rotation about ``n`` moves ``f`` toward ``+a``, so
    the angle from the middle finger's projected proximal bone to finger ``i``'s, positive
    toward the thumb, is ``atan2((Pi e_i x Pi e_mid) . n, Pi e_i . Pi e_mid)``. Ill
    conditioned when ``Pi e`` is short (MCP flexion near 90 deg).

    ``mcp_mode="decomposed"``: ``asin(e_mid . a) - asin(e_i . a)``, the difference of the
    lateral components of the proximal bones (equal to the literal angle for bones in the
    palm plane; invariant to a flexion about ``a``). The middle finger gets 0 in both modes.
    """
    if mcp_mode not in ("decomposed", "literal"):
        raise ValueError(f"mcp_mode must be 'decomposed' or 'literal', got {mcp_mode!r}")
    bones = np.asarray(bones, np.float64)
    if mcp_mode == "decomposed":
        a = np.asarray(W_H, np.float64)[:, :, 1]

        def lateral(e: np.ndarray) -> np.ndarray:
            return np.arcsin(np.clip(np.sum(e * a, axis=-1), -1.0, 1.0))

        mid_l = lateral(bones[:, 4 * FINGERS.index("middle") + 1])
        out = np.zeros((len(bones), len(LONG_FINGERS)))
        for i, finger in enumerate(LONG_FINGERS):
            if finger != "middle":
                out[:, i] = mid_l - lateral(bones[:, 4 * FINGERS.index(finger) + 1])
        return out
    n = np.asarray(W_H, np.float64)[:, :, 2]

    def project(v: np.ndarray) -> np.ndarray:
        return v - np.sum(v * n, axis=-1, keepdims=True) * n

    mid = project(bones[:, 4 * FINGERS.index("middle") + 1])
    out = np.zeros((len(bones), len(LONG_FINGERS)))
    for i, finger in enumerate(LONG_FINGERS):
        e = project(bones[:, 4 * FINGERS.index(finger) + 1])
        out[:, i] = np.arctan2(np.sum(np.cross(e, mid) * n, axis=-1), np.sum(e * mid, axis=-1))
    return out


def fused_chord_angles(keypoints: np.ndarray) -> np.ndarray:
    """``[T, 4]`` (index..pinky) angle between the proximal bone MCP -> PIP and the chord
    PIP -> TIP, radians: the hinge a fused finger's PIP copies (module docstring)."""
    kp = np.asarray(keypoints, np.float64)
    out = np.zeros((len(kp), len(LONG_FINGERS)))
    for i, finger in enumerate(LONG_FINGERS):
        mcp, pip, _, tip = FINGER_KEYPOINTS[finger]
        prox = kp[:, pip] - kp[:, mcp]
        chord = kp[:, tip] - kp[:, pip]
        cos = np.sum(prox * chord, -1) / np.maximum(np.linalg.norm(prox, axis=-1) * np.linalg.norm(chord, axis=-1),
                                                     1e-12)
        out[:, i] = np.arccos(np.clip(cos, -1.0, 1.0))
    return out


def fused_rest_bends(robot: "RobotHand", mcp_mode: McpMode = "decomposed") -> np.ndarray:
    """``[4, 2]`` rest bends ``beta`` (MCP, PIP) of the fused fingers among index..pinky, radians:
    the robot's own hinge readings at ``theta = 0`` (its keypoints read as a human hand: the Eq. 5
    MCP in ``mcp_mode`` and :func:`fused_chord_angles`) less ``flexion_sign`` x its joint angles
    there (``p_j(0)``, the follower's offset). Zero rows for unfused fingers."""
    out = np.zeros((len(LONG_FINGERS), 2))
    fused = [i for i, f in enumerate(LONG_FINGERS) if robot.config.fingers[f].segments == FUSED_SEGMENTS]
    if not fused:
        return out
    hand = robot_hand_sequence(robot, np.zeros((1, 6 + robot.n_joints)))
    flex = flexion_angles(hand.bone_directions(), palm_frames_from_keypoints(hand.keypoints), hand.side, mcp_mode)
    chord = fused_chord_angles(hand.keypoints)
    sign = float(robot.config.flexion_sign)
    for i in fused:
        spec = robot.config.fingers[LONG_FINGERS[i]]
        at_rest = [robot.joint_coupling[j][1][0] for j in spec.flexion_joints]  # p_j(0) = coef[0]
        out[i] = flex[0, i, 0] - sign * at_rest[0], chord[0, i] - sign * at_rest[1]
    return out


def _fit_column(phi: np.ndarray, hinges: list[tuple[int, int, tuple[float, ...]]], iters: int = 20) -> np.ndarray:
    """``argmin_theta sum_j (p_j(theta) - phi[:, i_j, h_j])^2`` per frame ``[T]`` (module docstring)."""
    poly = np.polynomial.polynomial
    coef = [np.asarray(c, np.float64) for _, _, c in hinges]
    target = [phi[:, i, h] for i, h, _ in hinges]
    c1 = [c[1] if len(c) > 1 else 0.0 for c in coef]
    theta = sum(a * (t - c[0]) for a, t, c in zip(c1, target, coef, strict=True)) / sum(a * a for a in c1)
    if all(len(c) <= 2 for c in coef):
        return theta
    dcoef = [poly.polyder(c) for c in coef]
    for _ in range(iters):  # Gauss-Newton
        r = [poly.polyval(theta, c) - t for c, t in zip(coef, target, strict=True)]
        g = [poly.polyval(theta, d) for d in dcoef]
        theta = theta - sum(a * b for a, b in zip(g, r, strict=True)) / sum(a * a for a in g)
    return theta


# --------------------------------------------------------------------------- robot as a "human"


def robot_keypoints(robot: "RobotHand", q: np.ndarray | torch.Tensor) -> np.ndarray:
    """Robot keypoints ``[B, 21, 3]`` in the MANO order of :mod:`extreme_motion_retargeting.human.regions`.

    ``g_0`` is the robot hand centre (``palm_keypoint_links["hand_centre"]``); per finger the
    four keypoints are the origins of the proximal, middle and distal segment links and of
    the fingertip frame (thumb: MC origin as CMC, PP origin as MCP, DP origin as IP; a fused
    finger's DIP is the middle of its PIP -> TIP chord). The
    bone between consecutive keypoints is then exactly the robot link long axis
    (``long_axis_local``, link origin -> next segment origin or tip frame). On SHARPA the
    proximal link origins of index..pinky coincide with the knuckle frames that define
    ``W^R``, so the palm frame of these keypoints is ``R_wrist W^R``. Used to build
    robot-generated test hands (exact copy checks of Eqs. 5-9).
    """
    q = torch.as_tensor(q, dtype=robot.dtype, device=robot.device).reshape(-1, robot.dof)
    poses = robot.link_poses(q).detach().cpu().double().numpy()
    idx = robot.link_index
    cfg = robot.config
    kp = np.zeros((len(q), 21, 3))
    kp[:, WRIST] = poses[:, idx[cfg.palm_keypoint_links["hand_centre"]], :3, 3]
    for finger in FINGERS:
        spec = cfg.fingers[finger]
        links = [spec.segment_links[s] for s in spec.segments] + [spec.tip_frame]
        if spec.segments == FUSED_SEGMENTS:
            # No DIP joint: the DIP keypoint is the middle of the fused link's chord PIP -> TIP
            # (only the chord direction enters the initializer).
            mcp, pip, dip, tip = FINGER_KEYPOINTS[finger]
            kp[:, mcp], kp[:, pip], kp[:, tip] = (poses[:, idx[l], :3, 3] for l in links)
            kp[:, dip] = 0.5 * (kp[:, pip] + kp[:, tip])
            continue
        for j, link in zip(FINGER_KEYPOINTS[finger], links, strict=False):
            kp[:, j] = poses[:, idx[link], :3, 3]
    return kp


def robot_hand_sequence(robot: "RobotHand", q: np.ndarray | torch.Tensor, fps: float = 30.0) -> HumanHandSequence:
    """A minimal :class:`HumanHandSequence` generated by the robot at configurations ``q[T, dof]``.

    Keypoints from :func:`robot_keypoints`; the "mesh" has one vertex per fingertip at the
    robot pad apex with the robot belly axis as its normal (so ``pad_normal`` is the robot
    ``b_i``) and no faces. Only the keypoint- and pad-normal-based quantities of the
    initializer are meaningful on it.
    """
    q_t = torch.as_tensor(q, dtype=robot.dtype, device=robot.device).reshape(-1, robot.dof)
    poses = robot.link_poses(q_t)
    apex = robot.apex_world(poses).detach().cpu().double().numpy()
    belly = robot.belly_world(poses).detach().cpu().double().numpy()
    belly /= np.linalg.norm(belly, axis=-1, keepdims=True)
    return HumanHandSequence(
        keypoints=robot_keypoints(robot, q_t),
        vertices=apex,
        faces=np.zeros((0, 3), dtype=np.int64),
        vertex_normals=belly,
        vertex_region=np.asarray([region_index(distal_region(f)) for f in FINGERS]),
        fps=fps,
        tip_apex_vertex=np.arange(len(FINGERS)),
        side=robot.config.side,
        vertex_palmar=np.ones(len(FINGERS), dtype=bool),
        meta={"source": f"robot:{robot.name}"},
    )


# --------------------------------------------------------------------------- initializer


class GeometricInitializer:
    """App. C geometric initializer: ``.initialize(hand) -> q^init[T, dof]``.

    Args:
        robot: the robot hand (``q = [t, omega, theta]`` layout).
        thumb_map: Eq. 8 map; ``None`` uses :func:`default_thumb_map` (fitted on the
            synthetic episodes plus random synthetic thumb sweeps, and cached), loaded on first
            use. Ignored for ``thumb_mode="lstsq"``. The default map is valid only for thumbs
            like those of :mod:`extreme_motion_retargeting.human.synthetic` (its error against the
            App. C minimizer is in the cached map's ``meta["heldout_error_deg"]`` /
            ``meta["heldout_sweep_error_deg"]``); for real data pass a map fitted on that data. Frames whose features fall outside
            the map's training feature box are flagged (``components()["thumb_in_domain"]``)
            and a ``RuntimeWarning`` is issued once per initializer.
        flexion_gain: gain on the Eq. 5 flexion copy of index..pinky (1.0 = exact copy).
        mcp_mode: ``"decomposed"`` (default) or ``"literal"`` reading of Eq. 5 at the MCP and
            of Eq. 6 (module docstring).
        thumb_mode: ``"affine"`` (Eq. 8) or ``"lstsq"`` (the per-frame App. C least squares
            the map replaces; used to fit the map).
        thumb_weights, thumb_normal_weight: least-squares weights of ``"lstsq"`` mode.
    """

    def __init__(
        self,
        robot: "RobotHand",
        thumb_map: ThumbAffineMap | None = None,
        *,
        flexion_gain: float = 1.0,
        mcp_mode: McpMode = "decomposed",
        thumb_mode: ThumbMode = "affine",
        thumb_weights: tuple[float, float, float] = DEFAULT_BONE_WEIGHTS,
        thumb_normal_weight: float = DEFAULT_NORMAL_WEIGHT,
    ) -> None:
        if thumb_mode not in ("affine", "lstsq"):
            raise ValueError(f"thumb_mode must be 'affine' or 'lstsq', got {thumb_mode!r}")
        if mcp_mode not in ("decomposed", "literal"):
            raise ValueError(f"mcp_mode must be 'decomposed' or 'literal', got {mcp_mode!r}")
        self.robot = robot
        self.mcp_mode = mcp_mode
        self.flexion_gain = float(flexion_gain)
        self.thumb_mode = thumb_mode
        self.thumb_weights = tuple(float(w) for w in thumb_weights)
        self.thumb_normal_weight = float(thumb_normal_weight)
        self._thumb_map = thumb_map
        self._warned_domain = False
        if thumb_map is not None and thumb_map.joint_names != thumb_joint_names(robot):
            raise ValueError(f"thumb map joints {thumb_map.joint_names} do not match {thumb_joint_names(robot)}")
        self.W_R = robot.rest_palm_frame().detach().cpu().double().numpy()  # Eq. 7, once
        self.lower = robot.q_lower.detach().cpu().double().numpy()
        self.upper = robot.q_upper.detach().cpu().double().numpy()
        self.flexion_sign = float(robot.config.flexion_sign)
        self.thumb_index = thumb_joint_indices(robot)
        # Eq. 5 hinges grouped by the theta column they drive: column -> [(finger i, hinge h, law)];
        # hinge h = 0, 1, 2 (MCP, PIP, DIP) of flexion_angles, FUSED_HINGE for a fused PIP; law =
        # the joint's polynomial in the column (RobotHand.joint_coupling, (0, 1) when actuated).
        groups: dict[int, list[tuple[int, int, tuple[float, ...]]]] = {}
        for i, f in enumerate(LONG_FINGERS):
            spec = robot.config.fingers[f]
            fused = spec.segments == FUSED_SEGMENTS
            for h, joint in enumerate(spec.flexion_joints):
                col, law = robot.joint_coupling[joint]
                groups.setdefault(col, []).append((i, FUSED_HINGE if fused and h == 1 else h, tuple(law)))
        self.flexion_groups = list(groups.items())
        self.fused = np.asarray([robot.config.fingers[f].segments == FUSED_SEGMENTS for f in LONG_FINGERS])
        self.has_fused = bool(self.fused.any())
        self.fused_bend = fused_rest_bends(robot, mcp_mode)  # [4, 2] (MCP, PIP); zeros if none fused
        abd, abd_fingers = [], []
        for i, f in enumerate(LONG_FINGERS):
            if not robot.abduction_joint_index[f]:
                continue  # no abduction joint (RP Hand): no Eq. 6 term
            if len(robot.abduction_joint_index[f]) != 1:
                raise ValueError(f"{f}: Eq. 6 needs exactly one abduction joint")
            abd.append(robot.abduction_joint_index[f][0]), abd_fingers.append(i)
        self.abduction_index = np.asarray(abd, dtype=np.int64)
        self.abduction_fingers = np.asarray(abd_fingers, dtype=np.int64)
        self.abduction_sign = np.asarray([robot.abduction_sign[LONG_FINGERS[i]] for i in abd_fingers])
        assigned = set(self.thumb_index) | set(groups) | set(self.abduction_index)
        # ASSUMPTION: joints that none of Eqs. 5, 6, 8 addresses (SHARPA: right_pinky_CMC, the
        # pinky metacarpal cupping joint) stay at 0 (then clipped to the limits; 0 is SHARPA's
        # lower limit, the flat palm). The human palm segment g0 -> pinky MCP is copied by
        # the palm frame only.
        self.unassigned_joints = [robot.joint_names[j] for j in range(robot.n_joints) if j not in assigned]

    @property
    def thumb_map(self) -> ThumbAffineMap:
        """The Eq. 8 map (default map fitted and cached on first access)."""
        if self._thumb_map is None:
            self._thumb_map = default_thumb_map(self.robot)
        return self._thumb_map

    # ------------------------------------------------------------------ pieces
    def wrist_rotation(self, hand: HumanHandSequence) -> np.ndarray:
        """Eq. 7: ``R^init[T, 3, 3] = W^H (W^R)^T``."""
        self._check_side(hand)
        return wrist_rotation(hand, self.W_R)

    def _check_side(self, hand: HumanHandSequence) -> None:
        if hand.side != self.robot.config.side:
            raise ValueError(f"{hand.side} human hand cannot initialize a {self.robot.config.side} robot hand")

    def _thumb(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.thumb_mode == "lstsq":
            th = solve_thumb_lstsq(self.robot, x, self.thumb_weights, self.thumb_normal_weight)
            return th, np.ones(len(x), dtype=bool)
        m = self.thumb_map
        inside = m.in_domain(x)
        if not inside.all() and not self._warned_domain:
            self._warned_domain = True
            warnings.warn(
                f"{int((~inside).sum())} of {len(x)} frames have Eq. 8 thumb features outside the "
                "thumb map's training range; the affine thumb copy may be far from the App. C "
                "least-squares minimizer there (fit a map on this data, or use thumb_mode='lstsq')",
                RuntimeWarning,
                stacklevel=3,
            )
        return m(x), inside  # Eq. 8

    def components(self, hand: HumanHandSequence) -> dict[str, Any]:
        """All intermediate quantities, for diagnostics (numpy float64).

        Keys: ``R_init [T,3,3]`` and ``omega_init [T,3]`` (Eq. 7), ``t_init [T,3]`` (Eq. 9),
        ``theta_init [T,N]`` (before clipping), ``theta [T,N]`` (clipped, the output),
        ``flexion [T,4,3]`` (raw Eq. 5 angles of index..pinky, before gain and sign; the MCP
        column is signed in ``mcp_mode="decomposed"``), ``flexion_fused [T,4]`` (raw fused-PIP
        chord angles, :func:`fused_chord_angles`; None for a robot without fused fingers),
        ``abduction [T,4]`` (raw Eq. 6 angles, positive toward the thumb), ``x_thumb
        [T,12]`` (Eq. 8 features), ``theta_thumb [T,5]`` (Eq. 8 output before clipping),
        ``thumb_in_domain [T]`` (features inside the map's training box; all True in
        ``"lstsq"`` mode),
        ``apex_wrist [T,5,3]`` (robot pad apexes at ``theta`` in the wrist frame).
        """
        self._check_side(hand)
        T = hand.num_frames
        R = wrist_rotation(hand, self.W_R)  # Eq. 7
        omega = continuous_axis_angle(R)
        bones = hand.bone_directions()  # [T, 20, 3]
        W_H = palm_frames_from_keypoints(hand.keypoints)

        theta = np.zeros((T, self.robot.n_joints))
        flex = flexion_angles(bones, W_H, hand.side, self.mcp_mode)  # Eq. 5
        phi = self.flexion_gain * self.flexion_sign * flex
        fused = fused_chord_angles(hand.keypoints) if self.has_fused else None
        if fused is not None:  # fused fingers: relative to the robot's rest bends (module docstring)
            mcp = self.flexion_sign * (self.flexion_gain * flex[:, :, 0] - self.fused_bend[None, :, 0])
            phi[:, :, 0] = np.where(self.fused[None], mcp, phi[:, :, 0])
            fused_phi = self.flexion_sign * (self.flexion_gain * fused - self.fused_bend[None, :, 1])
            phi = np.concatenate([phi, fused_phi[:, :, None]], axis=2)  # hinge FUSED_HINGE
        for col, hinges in self.flexion_groups:
            if len(hinges) == 1 and hinges[0][2] == (0.0, 1.0):
                theta[:, col] = phi[:, hinges[0][0], hinges[0][1]]
            else:  # least squares over the hinges this column drives (module docstring)
                theta[:, col] = _fit_column(phi, hinges)
        abd = abduction_angles(bones, W_H, self.mcp_mode)  # Eq. 6
        theta[:, self.abduction_index] = self.abduction_sign[None] * abd[:, self.abduction_fingers]
        x = thumb_features(hand, R)  # Eq. 8 features
        th_thumb, thumb_in_domain = self._thumb(x)
        theta[:, self.thumb_index] = th_thumb

        # ASSUMPTION (order of Eq. 9 and the clipping): theta^init is clipped to the joint
        # limits *before* the apexes a_i(theta^init) of Eq. 9 are evaluated, so t^init seats
        # the fingertips of the pose that is actually returned.
        clipped = np.clip(theta, self.lower, self.upper)
        th_t = torch.as_tensor(clipped, dtype=self.robot.dtype, device=self.robot.device)
        with torch.no_grad():
            apex = self.robot.apex_world(self.robot.link_poses_from_theta(th_t))  # wrist frame
        apex = apex.detach().cpu().double().numpy()
        # Eq. 9: t = mean_i g_TIP_i - R mean_i a_i(theta).
        t = hand.fingertips().mean(axis=1) - np.einsum("tij,tj->ti", R, apex.mean(axis=1))
        return {
            "R_init": R,
            "omega_init": omega,
            "t_init": t,
            "theta_init": theta,
            "theta": clipped,
            "flexion": flex,
            "flexion_fused": fused,
            "abduction": abd,
            "x_thumb": x,
            "theta_thumb": th_thumb,
            "thumb_in_domain": thumb_in_domain,
            "apex_wrist": apex,
        }

    def initialize(self, hand: HumanHandSequence) -> np.ndarray:
        """``q^init[T, dof]`` (float64) in the layout ``[t, omega, theta]`` (App. C)."""
        c = self.components(hand)
        return np.concatenate([c["t_init"], c["omega_init"], c["theta"]], axis=-1)

    __call__ = initialize


__all__ = [
    "GeometricInitializer",
    "HINGE_BONES",
    "LONG_FINGERS",
    "abduction_angles",
    "continuous_axis_angle",
    "flexion_angles",
    "fused_chord_angles",
    "fused_rest_bends",
    "robot_hand_sequence",
    "robot_keypoints",
    "wrist_rotation",
]
