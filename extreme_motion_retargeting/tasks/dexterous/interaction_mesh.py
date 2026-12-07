"""Keypoints + object mesh: interaction-mesh retargeting (TopoRetarget's method) on frax and ElastiQP.

The input is what a hand tracker and an object tracker give: the 21 hand keypoints (wrist; thumb
CMC, MCP, IP, tip; MCP, PIP, DIP, tip of the index, middle, ring and little fingers) and the
object (mesh, convex parts, per-frame pose). No hand mesh and no contact labels. The method is
TopoRetarget's (wuji-technology/toporetarget, its solver defaults in
:class:`~extreme_motion_retargeting.tasks.dexterous.config.InteractionMeshSettings`):

* **Wrist.** A palm frame per frame from keypoints 0 / 5 / 9 (:func:`palm_frame`, the MANO
  convention), composed with the robot's alignment (:func:`palm_align`, from the robot at rest).
  The problem is posed in that frame. The robot root sits at a bounded 6-DoF offset (translation,
  XYZ Euler angles) that is pulled toward zero. When keypoint 0 is a frame fixed on the root rather
  than the root itself (a wrist frame above a forearm stub), the frame's origin is the root origin
  less that frame's offset (:meth:`InteractionMeshRetargeter.root_origins`).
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

import jax
import jax.numpy as jnp

from extreme_motion_retargeting.tasks.dexterous.config import InteractionMeshSettings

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

    * ``links``: one link per keypoint, the keypoint is its origin. Keypoint 0 (the wrist) is the
      root link or a frame fixed to it without rotation.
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
    for k, f in zip((2, 3, 4, 5), ("index", "middle", "ring", "pinky"), strict=True):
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


def _linker_hand_l20_right() -> KeypointMap:
    # The same rule on the Linker Hand L20: the wrist on wrist_site, the top of the palm body's forearm
    # stub (the root's origin, the wrist mount, is 34 mm lower); the thumb's CMC / MCP / IP on the origins
    # of thumb_metacarpals / thumb_proximal / thumb_distal (the CMC pitch, MCP and DIP frames); each
    # finger's MCP / PIP / DIP on <finger>_proximal / _middle / _distal (the flexion frames); the tips on
    # the fingertip frames (both frames by scripts/setup/derive_linker_hand.py). The thumb's CMC yaw and roll carriers
    # (thumb_metacarpals_base1 / _base2) and the MCP roll yokes (<finger>_metacarpals) sit inside the palm
    # and knuckles and stay out of the hand-object rows, like Dex5's Link_11R / Link_k1R.
    links = ["wrist_site", "thumb_metacarpals", "thumb_proximal", "thumb_distal", "thumb_tip"]
    for f in ("index", "middle", "ring", "pinky"):
        links += [f"{f}_proximal", f"{f}_middle", f"{f}_distal", f"{f}_tip"]
    excluded = ("thumb_metacarpals_base1", "thumb_metacarpals_base2") + tuple(
        f"{f}_metacarpals" for f in ("index", "middle", "ring", "pinky"))
    return KeypointMap(tuple(links), ("index_proximal", "middle_proximal"), excluded)


def _linker_hand_o6_right() -> KeypointMap:
    # The Linker Hand O6: the wrist on the palm body; each finger's MCP / PIP on rh_<finger>_proximal /
    # rh_<finger>_distal and its DIP on the DIP frame rh_<finger>_dip_site of
    # scripts/setup/derive_linker_hand.py (the PIP drives one rigid link to the fingertip, as on the RP
    # Hand). The thumb by its anatomy rather than its segment links: its metacarpal link runs from the CMC
    # pitch to the vendor's rh_thumb_ip joint (45.5 mm, the human MCP) and its distal link spans both
    # phalanges, so the CMC / MCP / IP keypoints sit on rh_thumb_metacarpals / rh_thumb_distal and the IP
    # frame rh_thumb_ip_site (the rotation housing rh_thumb_metacarpals_base2 is 13 mm long). The tips on
    # the fingertip frames. Every link is a real body surface, so none is left out of the rows.
    links = ["rh_hand_base_link", "rh_thumb_metacarpals", "rh_thumb_distal", "rh_thumb_ip_site", "rh_thumb_tip"]
    for f in ("index", "middle", "ring", "pinky"):
        links += [f"rh_{f}_proximal", f"rh_{f}_distal", f"rh_{f}_dip_site", f"rh_{f}_tip"]
    return KeypointMap(tuple(links), ("rh_index_proximal", "rh_middle_proximal"))


KEYPOINT_MAPS: dict[str, KeypointMap] = {
    "sharpa_wave": _sharpa_wave_right(),
    "unitree_dex5": _unitree_dex5_right(),
    "wuji_hand2": _wuji_hand2_right(),
    "rp_hand": _rp_hand_right(),
    "linker_hand_l20": _linker_hand_l20_right(),
    "linker_hand_o6": _linker_hand_o6_right(),
}


# --------------------------------------------------------------------------- geometry helpers (NumPy)
def _palm_frame_svd_single(keypoints: np.ndarray) -> np.ndarray:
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


def palm_frame(keypoints: np.ndarray) -> np.ndarray:
    """``[..., 3, 3]`` palm frame (MANO convention) of ``[..., 21, 3]`` keypoints, from keypoints 0 / 5 / 9."""
    kp = np.asarray(keypoints, np.float64)
    a = kp[..., 0, :] - kp[..., 9, :]
    b = kp[..., 5, :] - kp[..., 9, :]
    na = np.sqrt(np.sum(a * a, axis=-1, keepdims=True))
    c = np.cross(b, a)
    nc = np.sqrt(np.sum(c * c, axis=-1, keepdims=True))
    degen = (na[..., 0] < 1e-12) | (nc[..., 0] < 1e-12)
    if np.any(degen):
        if kp.ndim == 2:
            return _palm_frame_svd_single(kp)
        out = np.empty(kp.shape[:-2] + (3, 3), dtype=np.float64)
        ok = ~degen
        if np.any(ok):
            xo = a[ok] / na[ok]
            no = c[ok] / nc[ok]
            out[ok] = np.stack([xo, no, np.cross(xo, no)], axis=-1)
        for idx in np.argwhere(degen):
            t = tuple(idx)
            out[t] = _palm_frame_svd_single(kp[t])
        return out
    x = a / na
    normal = c / nc
    z = np.cross(x, normal)
    return np.stack([x, normal, z], axis=-1)


_palm_frame = palm_frame  # frame_data's ``palm_frame`` argument hides the function there


def _euler_xyz_to_matrix(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, np.float64)
    c = np.cos(e)
    s = np.sin(e)
    c0, c1, c2 = c[..., 0], c[..., 1], c[..., 2]
    s0, s1, s2 = s[..., 0], s[..., 1], s[..., 2]
    out = np.empty(e.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = c1 * c2
    out[..., 0, 1] = -c1 * s2
    out[..., 0, 2] = s1
    out[..., 1, 0] = s0 * s1 * c2 + c0 * s2
    out[..., 1, 1] = c0 * c2 - s0 * s1 * s2
    out[..., 1, 2] = -s0 * c1
    out[..., 2, 0] = s0 * s2 - c0 * s1 * c2
    out[..., 2, 1] = c0 * s1 * s2 + s0 * c2
    out[..., 2, 2] = c0 * c1
    return out


def _matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, np.float64)
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    q_sq = np.stack(
        (
            1.0 + m00 + m11 + m22,
            1.0 + m00 - m11 - m22,
            1.0 - m00 + m11 - m22,
            1.0 - m00 - m11 + m22,
        ),
        axis=-1,
    )
    q_abs = np.sqrt(np.maximum(q_sq, 0.0))
    best = np.argmax(q_abs, axis=-1)
    cands = np.stack(
        (
            np.stack((q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01), axis=-1),
            np.stack((m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20), axis=-1),
            np.stack((m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21), axis=-1),
            np.stack((m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2), axis=-1),
        ),
        axis=-2,
    )
    q = np.take_along_axis(cands, best[..., None, None], axis=-2)[..., 0, :]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., :1] < 0.0, -q, q)
    w, v = q[..., 0], q[..., 1:]
    n_sq = np.sum(v * v, axis=-1)
    small = n_sq < 1e-12
    n_safe = np.sqrt(np.where(small, 1.0, n_sq))
    w_safe = np.maximum(w, 0.5)
    scale = np.where(
        small,
        (2.0 / w_safe) * (1.0 - n_sq / (3.0 * w_safe * w_safe)),
        2.0 * np.arctan2(n_safe, w) / n_safe,
    )
    return v * scale[..., None]


def _unwrap_rotvec(rotvec: np.ndarray) -> np.ndarray:
    rv = np.asarray(rotvec, np.float64).copy()
    T = len(rv)
    if T <= 1:
        return rv
    th = np.sqrt(np.sum(rv * rv, axis=1))
    valid = th > 1e-9
    u = np.zeros_like(rv)
    u[valid] = rv[valid] / th[valid, None]
    two_pi = 2.0 * math.pi
    inv_two_pi = 1.0 / two_pi
    k0 = np.zeros(T - 1, dtype=np.float64)
    v1 = valid[1:]
    k0[v1] = np.round((np.sum(u[1:][v1] * rv[:-1][v1], axis=1) - th[1:][v1]) * inv_two_pi)
    nz = np.flatnonzero(k0 != 0.0)
    if len(nz) == 0:
        return rv
    start = int(nz[0]) + 1
    ux_l, uy_l, uz_l = u[:, 0].tolist(), u[:, 1].tolist(), u[:, 2].tolist()
    th_l = th.tolist()
    val_l = valid.tolist()
    wpx, wpy, wpz = float(rv[start - 1, 0]), float(rv[start - 1, 1]), float(rv[start - 1, 2])
    for t in range(start, T):
        if val_l[t]:
            ux, uy, uz, tht = ux_l[t], uy_l[t], uz_l[t], th_l[t]
            s = tht + two_pi * round((ux * wpx + uy * wpy + uz * wpz - tht) * inv_two_pi)
            wpx, wpy, wpz = ux * s, uy * s, uz * s
            rv[t, 0], rv[t, 1], rv[t, 2] = wpx, wpy, wpz
        else:
            wpx, wpy, wpz = float(rv[t, 0]), float(rv[t, 1]), float(rv[t, 2])
    return rv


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


def laplacian_topology(
    points: np.ndarray, decay_k: float, eps: float = 1e-6, *, return_neighbors: bool = False
) -> Any:
    """``[N, N]`` Laplacian of the Delaunay interaction mesh over ``points``:
    ``L[i, i] = 1``, ``L[i, j] = -w_ij / sum_j w_ij`` with ``w_ij = exp(-k |p_i - p_j|)`` over
    the tetrahedra's edges (TopoRetarget's ``calculate_laplacian_matrix``, mode "exp")."""
    n = len(points)
    indptr, j = delaunay_neighbors(points)
    deg = np.diff(indptr)
    i = np.repeat(np.arange(n), deg)
    diff = points[j] - points[i]
    w = np.exp(-decay_k * np.sqrt(np.sum(diff * diff, axis=1)))
    row = np.bincount(i, w, minlength=n)
    L = np.zeros((n, n))
    L[i, j] = -w / np.where(row[i] > eps, row[i], 1.0)
    has = np.flatnonzero(deg > 0)
    L[has, has] = 1.0
    if return_neighbors:
        return L, (indptr, j)
    return L


def palm_frames(keypoints: np.ndarray) -> np.ndarray:
    """``[T, 3, 3]`` :func:`palm_frame` of ``[T, 21, 3]`` keypoints, all frames at once."""
    points = np.asarray(keypoints, np.float64)[:, [0, 5, 9]]
    x_vector = points[:, 0] - points[:, 2]
    points = points - points.mean(1, keepdims=True)
    normal = np.linalg.svd(points)[2][:, 2]
    x = x_vector - np.sum(x_vector * normal, 1, keepdims=True) * normal
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    z = np.cross(x, normal)
    flip = np.sum(z * (points[:, 1] - points[:, 2]), 1) < 0
    normal[flip], z[flip] = -normal[flip], -z[flip]
    return np.stack([x, normal, z], 2)


def unwrap_rotvec(rotvec: np.ndarray) -> np.ndarray:
    """``[T, 3]`` axis-angle vectors moved, frame by frame, to the branch ``u (theta + 2 pi k)`` nearest the
    previous (unwrapped) frame; vectors shorter than 1e-9 stay. One pass over the frames where some
    ``k != 0`` (none on most clips)."""
    rv = np.array(rotvec, dtype=np.float64, copy=True)
    th = np.linalg.norm(rv, axis=1)
    ok = th > 1e-9
    u = np.where(ok[:, None], rv / np.where(ok, th, 1.0)[:, None], 0.0)
    k = np.round((np.sum(u[1:] * rv[:-1], 1) - th[1:]) / (2 * np.pi))
    jumps = np.flatnonzero(ok[1:] & (k != 0))
    if not len(jumps):
        return rv
    for t in range(int(jumps[0]) + 1, len(rv)):
        if ok[t]:
            rv[t] = u[t] * (th[t] + 2 * np.pi * np.round((u[t] @ rv[t - 1] - th[t]) / (2 * np.pi)))
    return rv


def _edge_laplacians(points: np.ndarray, indptr: np.ndarray, j: np.ndarray, decay_k: float, cols: int,
                     eps: float = 1e-6) -> np.ndarray:
    """``[F, N, cols]``: the first ``cols`` columns of :func:`laplacian_topology` of the frames
    ``points [F, N, 3]`` on one fixed set of Delaunay edges (CSR ``indptr``, ``j``), each frame's weights at
    its own points."""
    F, n = points.shape[:2]
    deg = np.diff(indptr)
    i = np.repeat(np.arange(n), deg)
    w = np.exp(-decay_k * np.linalg.norm(points[:, j] - points[:, i], axis=2))
    row = np.zeros((F, n))
    has = np.flatnonzero(deg > 0)
    row[:, has] = np.add.reduceat(w, indptr[has], axis=1)
    keep = j < cols
    L = np.zeros((F, n, cols))
    L[:, i[keep], j[keep]] = -w[:, keep] / np.where(row[:, i[keep]] > eps, row[:, i[keep]], 1.0)
    diag = has[has < cols]
    L[:, diag, diag] = 1.0
    return L


def strided_topology(points: np.ndarray, decay_k: float, stride: int, frames: np.ndarray | None = None,
                     cols: int | None = None, span: int = 0, disp_tol: float = 0.0,
                     return_edges: bool = False) -> tuple[np.ndarray, int] | tuple[np.ndarray, int, list]:
    """``[F, N, cols]`` Laplacians (their first ``cols`` columns, default all) of the interaction meshes of
    ``points [F, N, 3]``: Delaunay on every ``stride``-th entry, its edges kept for up to ``stride - 1``
    following entries (:func:`_edge_laplacians`). ``frames`` (the clip frame of each entry): a run of kept
    edges also ends where it would cover more than ``span`` clip frames (``span`` 0: ``stride`` consecutive
    frames) or where any point moves more than ``disp_tol`` (0: unchecked). Also returns the number of
    Delaunay runs (and the ``(frame, indptr, indices)`` runs when ``return_edges`` is True)."""
    F = len(points)
    stride = max(int(stride), 1)
    cols = points.shape[1] if cols is None else int(cols)
    out = np.zeros((F, points.shape[1], cols))
    t = np.arange(F) if frames is None else np.asarray(frames)
    span = int(span) if span > 0 else stride - 1
    tol2 = float(disp_tol) ** 2
    edges, a = [], 0
    while a < F:
        b = a + 1
        near_a = np.sum(points[a] * points[a], axis=-1) < 0.15 ** 2 if tol2 > 0.0 else None
        if near_a is not None and not near_a.any():
            near_a = None
        while b < F and b - a < stride and t[b] - t[a] <= span:
            if tol2 > 0.0:
                diff = points[b, near_a] - points[a, near_a] if near_a is not None else points[b] - points[a]
                if float(np.max(np.sum(diff * diff, axis=-1))) > tol2:
                    break
            b += 1
        indptr, j = delaunay_neighbors(points[a])
        edges.append((int(t[a]), indptr, j))
        out[a:b] = _edge_laplacians(points[a:b], indptr, j, decay_k, cols)
        a = b
    return (out, len(edges), edges) if return_edges else (out, len(edges))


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


_SAMPLE_MESH_MEMO = None


def _mesh_sample_tables(mesh: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    md = getattr(mesh, "__dict__", None)
    if md is not None and "_im_sample_tables" in md:
        return md["_im_sample_tables"]
    global _SAMPLE_MESH_MEMO
    from extreme_motion_retargeting.array_cache import array_key
    from extreme_motion_retargeting.prep import Memo

    if _SAMPLE_MESH_MEMO is None:
        _SAMPLE_MESH_MEMO = Memo(limit=32)
    verts = np.asarray(mesh.vertices, np.float64)
    faces = np.asarray(mesh.faces, np.int64)
    key = array_key(verts, faces)

    def build() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        adj = np.asarray(mesh.face_adjacency, np.int64).reshape(-1, 2)
        ang = np.abs(np.asarray(mesh.face_adjacency_angles, np.float64))
        if adj.size and ang.size:
            curv = np.zeros(len(faces))
            np.add.at(curv, adj[:, 0], ang)
            np.add.at(curv, adj[:, 1], ang)
            curv = np.where(np.isfinite(curv) & (curv > 0.0), curv, 0.0)
            if curv.size and curv.max() > 0:
                curv = curv / curv.max()
        else:
            curv = np.ones(len(faces))
        return (
            curv,
            np.asarray(mesh.area_faces, np.float64),
            np.asarray(mesh.triangles_center, np.float64),
            np.asarray(mesh.triangles, np.float64),
        )

    out = _SAMPLE_MESH_MEMO.get(key, build)
    if md is not None:
        md["_im_sample_tables"] = out
    return out


def sample_object_points(mesh: Any, tips_local: np.ndarray, count: int, seed: int, sigma: float,
                         alpha: float) -> np.ndarray:
    """``[count, 3]`` object-frame surface points, faces drawn by area x (1 + curvature + alpha x
    fingertip proximity) (TopoRetarget's "proxcurv" sampler)."""
    curv, areas, centers, triangles = _mesh_sample_tables(mesh)
    tips = np.asarray(tips_local, np.float64).reshape(-1, 3)
    d2 = nearest_sq_distance(centers, tips)
    prox = np.exp(-0.5 * d2 / (sigma * sigma))
    prox = np.where(np.isfinite(prox) & (prox > 0.0), prox, 0.0)
    if prox.size and prox.max() > 0:
        prox = prox / prox.max()
    w = areas * (1.0 + curv + alpha * prox)
    if not np.all(np.isfinite(w)) or w.sum() <= 0:
        w = areas
    rng = np.random.default_rng(seed)
    fi = rng.choice(len(areas), size=count, replace=True, p=w / w.sum())
    uv = rng.random((count, 2))
    su = np.sqrt(uv[:, 0])
    bary = np.column_stack((1.0 - su, su * (1.0 - uv[:, 1]), su * uv[:, 1]))
    return np.einsum("nf,nfd->nd", bary, triangles[fi])


def _pad_parts_bucket(p_real: int) -> int:
    for b in (8, 16, 32):
        if p_real <= b:
            return b
    return 1 << int(math.ceil(math.log2(max(p_real, 1))))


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
    output filter (``InteractionMeshSettings.output_sg_window``) with the joints clipped to their limits;
    ``q_raw`` before the filter; ``q_filtered`` after the filter, before the clip (None when the path does not
    clip): the start of a frax variant on this keypoint prior, which bounds its joints itself."""

    q: np.ndarray
    q_solver: np.ndarray  # [T, 6 + J]: wrist offset (t, XYZ Euler) in the palm frame + joints
    palm_rotation: np.ndarray  # [T, 3, 3] keypoint palm frame x alignment (world)
    palm_origin: np.ndarray  # [T, 3] (keypoint 0)
    object_points_local: np.ndarray
    timing: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    q_raw: np.ndarray | None = None
    q_filtered: np.ndarray | None = None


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
        # Keypoint 0 (the wrist) is the root link or a frame fixed to it without rotation (Linker Hand L20:
        # the root is the bottom of a forearm stub, keypoint 0 a wrist frame at its top). The root origin
        # sits that frame's offset ``root_kp0`` (root frame) behind the wrist keypoint.
        k0, self.root_kp0 = idx[self.kmap.links[0]], np.zeros(3)
        while k0 != 0:
            src = m.link_src[k0]
            if src is None or src[0] != "fixed" or not np.allclose(src[2][:3, :3], np.eye(3), atol=1e-12):
                raise ValueError("keypoint 0 must map to the robot's root link or a frame fixed to it without rotation")
            self.root_kp0 = self.root_kp0 + np.asarray(src[2][:3, 3], np.float64)
            k0 = src[1]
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

            def split(ids, pts=pts):
                if len(ids) <= G:
                    return [ids]
                ax = int(np.argmax(np.ptp(pts[ids], 0)))
                o = ids[np.argsort(pts[ids, ax], kind="stable")]
                return split(o[: len(o) // 2], pts) + split(o[len(o) // 2:], pts)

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
        self._variants: dict[tuple[Any, ...], InteractionMeshRetargeter] = {}
        self._free_kin_cache: dict[str, Any] = {}

    def _free_kin_helper(self, thumb_map_path: str | None = None) -> Any:
        key = "" if thumb_map_path is None else str(thumb_map_path)
        cached = self._free_kin_cache.get(key)
        if cached is not None:
            return cached
        from pathlib import Path

        from extreme_motion_retargeting import params
        from extreme_motion_retargeting.paths import REPO_ROOT, resolve_repo_path
        from extreme_motion_retargeting.tasks.dexterous.config import load_task_config
        from extreme_motion_retargeting.tasks.dexterous.init import GeometricInitializer
        from extreme_motion_retargeting.tasks.dexterous.thumb_map import ThumbAffineMap

        tm_path = thumb_map_path
        if tm_path is None:
            rname = str(getattr(getattr(self.robot, "config", None), "name", "sharpa_wave"))
            try:
                cfg_p = resolve_repo_path(params.task_config_path("dexterous", "mano", rname))
                tm_path = load_task_config(cfg_p).objective.init_thumb_map
            except Exception:
                tm_path = None
        kw: dict[str, Any] = {}
        if tm_path is not None:
            p = Path(tm_path)
            kw["thumb_map"] = ThumbAffineMap.load(p if p.is_absolute() else REPO_ROOT / p)
        try:
            gi = GeometricInitializer(self.robot, **kw)
        except Exception:
            gi = None
        self._free_kin_cache[key] = gi
        return gi

    def fast_kinematic_free_hand(
        self,
        keypoints: np.ndarray,
        *,
        hand: Any = None,
        sg_window: int = 7,
        sg_order: int = 3,
        thumb_map_path: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        from extreme_motion_retargeting.human.hand import (
            bone_directions_from_keypoints,
            fallback_palmar_directions,
            palm_frames_from_keypoints,
        )
        from extreme_motion_retargeting.human.regions import distal_region, region_index
        from extreme_motion_retargeting.tasks.dexterous.init import (
            _fit_column,
            abduction_angles,
            flexion_angles,
            fused_chord_angles,
        )
        from extreme_motion_retargeting.tasks.dexterous.thumb_map import THUMB_BONES, thumb_features_from_arrays

        L = np.asarray(keypoints, np.float64)
        T = len(L)
        R_in = palm_frame(L) @ (OPERATOR2MANO_RIGHT @ self.align)
        o_in = self.root_origins(L, R_in)
        rotvec = _unwrap_rotvec(_matrix_to_rotvec(R_in))
        lo_j, hi_j = np.asarray(self.model.q_lower, np.float64), np.asarray(self.model.q_upper, np.float64)
        gi = self._free_kin_helper(thumb_map_path)
        if gi is not None:
            W_H = palm_frames_from_keypoints(L)
            bones = bone_directions_from_keypoints(L)
            theta = np.zeros((T, self.model.n_joints), dtype=np.float64)
            flex = flexion_angles(bones, W_H, "right", gi.mcp_mode)
            phi = gi.flexion_gain * gi.flexion_sign * flex
            fused = fused_chord_angles(L) if gi.has_fused else None
            if fused is not None:
                mcp = gi.flexion_sign * (gi.flexion_gain * flex[:, :, 0] - gi.fused_bend[None, :, 0])
                phi[:, :, 0] = np.where(gi.fused[None], mcp, phi[:, :, 0])
                fused_phi = gi.flexion_sign * (gi.flexion_gain * fused - gi.fused_bend[None, :, 1])
                phi = np.concatenate([phi, fused_phi[:, :, None]], axis=2)
            for col, hinges in gi.flexion_groups:
                if len(hinges) == 1 and hinges[0][2] == (0.0, 1.0):
                    theta[:, col] = phi[:, hinges[0][0], hinges[0][1]]
                else:
                    theta[:, col] = _fit_column(phi, hinges)
            abd = abduction_angles(bones, W_H, gi.mcp_mode)
            theta[:, gi.abduction_index] = gi.abduction_sign[None] * abd[:, gi.abduction_fingers]
            R_init = W_H @ gi.W_R.T
            if hand is not None and hasattr(hand, "pad_normals"):
                n_thumb = hand.pad_normals()[:, 0]
            else:
                n_thumb = fallback_palmar_directions(L, "right")[:, region_index(distal_region("thumb"))]
            x_th = thumb_features_from_arrays(bones[:, list(THUMB_BONES)], n_thumb, R_init)
            theta[:, gi.thumb_index], _ = gi._thumb(x_th)
            theta = np.clip(theta, lo_j, hi_j)
        else:
            theta = np.broadcast_to(0.5 * (lo_j + hi_j), (T, self.model.n_joints)).copy()
        from scipy.ndimage import gaussian_filter1d

        qs = np.concatenate([np.zeros((T, 6), dtype=np.float64), theta], axis=1)
        q_raw = np.concatenate([o_in, rotvec, theta], axis=1)
        if sg_window > 1 and T > 3:
            q_card = q_raw.copy()
            win = min(int(sg_window), T if T % 2 else T - 1)
            if win > sg_order:
                q_card[:, :6] = savgol_filter(q_raw[:, :6], window_length=win, polyorder=sg_order, axis=0, mode="interp")
            q_card[:, 6:] = gaussian_filter1d(theta, sigma=3.5, axis=0, mode="nearest")
        else:
            q_card = q_raw.copy()
        q_card[:, 6:] = np.clip(q_card[:, 6:], lo_j, hi_j)
        return q_card, q_raw, qs, R_in, o_in

    def _clip_joints(self, q_card: np.ndarray) -> np.ndarray:
        """``q_card`` with the joint columns back inside the URDF limits: the output Savitzky-Golay filter
        overshoots a joint that rests on a stop by a few mrad, while the solve itself stays inside."""
        out = np.array(q_card, dtype=np.float64, copy=True)
        lo = np.asarray(self.model.q_lower, np.float64)
        hi = np.asarray(self.model.q_upper, np.float64)
        out[:, 6:] = np.clip(out[:, 6:], lo, hi)
        return out

    @staticmethod
    def _near_frames(L: np.ndarray, parts: Any, pen_query: float) -> np.ndarray:
        T = len(L)
        cen, rad = parts.spheres()
        d_sph = np.sqrt(np.sum((L - cen[:, None, :]) ** 2, axis=-1)).min(axis=1) - rad
        cand = np.flatnonzero(d_sph < pen_query)
        near = np.zeros(T, dtype=bool)
        if not len(cand):
            return near
        pc, pr = parts.part_centers, parts.part_radii
        Lc = L[cand]
        if getattr(parts, "per_part", False):
            Rc, tc = parts.rotations[cand], parts.origins[cand]
            cw_p = np.einsum("tpij,pj->tpi", Rc, pc) + tc
            d2 = (
                np.sum(Lc * Lc, axis=-1)[..., None]
                + np.sum(cw_p * cw_p, axis=-1)[:, None, :]
                - 2.0 * (Lc @ np.swapaxes(cw_p, -1, -2))
            )
            near[cand] = (np.sqrt(np.maximum(d2.min(axis=1), 0.0)) - pr[None, :]).min(axis=1) < pen_query
        else:
            Rc, tc = parts.rotations[cand], parts.origins[cand]
            x_loc = np.einsum("tji,tkj->tki", Rc, Lc - tc[:, None])
            d2 = (
                np.sum(x_loc * x_loc, axis=-1)[..., None]
                + np.sum(pc * pc, axis=-1)[None, None, :]
                - 2.0 * (x_loc @ pc.T)
            )
            near[cand] = (np.sqrt(np.maximum(d2.min(axis=1), 0.0)) - pr[None, :]).min(axis=1) < pen_query
        return near

    # ------------------------------------------------------------------ preprocessing (NumPy)
    def frame_data(self, keypoints: np.ndarray, object_mesh: Any, object_poses: np.ndarray, parts: Any,
                   fps: float = 30.0, settings: InteractionMeshSettings | None = None, *,
                   contact_mask: np.ndarray | None = None, force_idle: bool = False,
                   palm_frame: tuple[np.ndarray, np.ndarray] | None = None,
                   frames: np.ndarray | None = None, samples: list[tuple] | None = None,
                   reuse_edges: list | None = None) -> dict:
        if palm_frame is not None or frames is not None or samples is not None or reuse_edges is not None:
            return self._frame_subset(keypoints, object_mesh, object_poses, parts, fps, palm_frame, frames, samples,
                                      reuse_edges)
        st = self.settings if settings is None else settings
        L = np.asarray(keypoints, np.float64)
        T = len(L)
        if force_idle or parts is None:
            return {"idle": True, "topology_s": 0.0, "delaunay_frames": 0,
                    "obj_local": np.zeros((0, 3), dtype=np.float64)}
        idle_q = float(getattr(st, "idle_query", st.pen_query))
        need_near = (
            st.idle_bypass
            or st.topo_stride > 1
            or int(getattr(st, "noncontact_stride", 1)) > 1
            or int(getattr(st, "iters_smooth", 0)) > 0
            or int(getattr(st, "iters_far", 0)) > 0
        )
        near_all = self._near_frames(L, parts, idle_q) if need_near else None
        has_contact = contact_mask is not None and bool(np.asarray(contact_mask, dtype=bool).any())
        if st.idle_bypass and not has_contact and near_all is not None and not near_all.any():
            return {"idle": True, "topology_s": 0.0, "delaunay_frames": 0,
                    "obj_local": np.zeros((0, 3), dtype=np.float64)}
        R_in_full = _palm_frame(L) @ (OPERATOR2MANO_RIGHT @ self.align)
        o_in_full = self.root_origins(L, R_in_full)
        nc_stride = int(getattr(st, "noncontact_stride", 1))
        if nc_stride > 1 and T >= 6:
            base_c = (
                np.asarray(contact_mask, dtype=bool)
                if contact_mask is not None
                else self._near_frames(L, parts, min(0.025, float(st.pen_query)))
            )
            keep = base_c.copy()
            for d in (1, 2, 3):
                keep[:-d] |= base_c[d:]
                keep[d:] |= base_c[:-d]
            keep[0] = True
            keep[-1] = True
            keep |= (np.arange(T) % nc_stride) == 0
            active_idx = np.flatnonzero(keep)
            if len(active_idx) == T:
                active_idx = None
        else:
            active_idx = None
        idx_sl = slice(None) if active_idx is None else active_idx
        L_s = L[idx_sl]
        T_s = len(L_s)
        R_in = R_in_full[idx_sl]
        o_in = o_in_full[idx_sl]
        near_frame = None if near_all is None else near_all[idx_sl]
        lm = np.einsum("tnj,tjk->tnk", L_s - o_in[:, None], R_in)
        e = lm[:, CHAIN_EDGES[:, 1]] - lm[:, CHAIN_EDGES[:, 0]]
        d_src = e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-12)
        first = (np.arange(T_s) == 0).astype(np.float64)
        w_smooth = np.full(T_s, st.smooth_weight * (st.reference_fps / float(fps)) ** 2)
        if isinstance(object_mesh, (list, tuple)):
            bodies = list(object_mesh)
            area = np.array([float(b.mesh.area) for b in bodies])
            share = st.object_samples * area / area.sum()
            counts = np.floor(share).astype(int)
            counts[np.argsort(-(share - counts))[: st.object_samples - counts.sum()]] += 1
            locs, worlds = [], []
            for b, n in zip(bodies, counts, strict=True):
                if n == 0:
                    continue
                P_full = np.asarray(b.poses, np.float64).reshape(T, 4, 4)
                tips = np.einsum("tnj,tjk->tnk", L[:, FINGERTIPS] - P_full[:, None, :3, 3], P_full[:, :3, :3]).reshape(-1, 3)
                loc = sample_object_points(b.mesh, tips, int(n), st.sampler_seed, st.sampler_sigma, st.sampler_alpha)
                P_s = P_full[idx_sl]
                locs.append(loc)
                worlds.append((loc @ np.swapaxes(P_s[:, :3, :3], -1, -2)) + P_s[:, None, :3, 3])
            obj_local, obj_world = np.concatenate(locs), np.concatenate(worlds, 1)
        else:
            poses_full = np.asarray(object_poses, np.float64).reshape(T, 4, 4)
            Ro_full, to_full = poses_full[:, :3, :3], poses_full[:, :3, 3]
            tips_local = np.einsum("tnj,tjk->tnk", L[:, FINGERTIPS] - to_full[:, None], Ro_full).reshape(-1, 3)
            obj_local = sample_object_points(object_mesh, tips_local, st.object_samples, st.sampler_seed,
                                             st.sampler_sigma, st.sampler_alpha)
            Ro_s, to_s = Ro_full[idx_sl], to_full[idx_sl]
            obj_world = (obj_local @ np.swapaxes(Ro_s, -1, -2)) + to_s[:, None]
        obj = (obj_world - o_in[:, None]) @ R_in
        t0 = time.perf_counter()
        n_all = N_KP + len(obj_local)
        pts = np.concatenate([lm, obj], axis=1)
        A = np.zeros((T_s, n_all, N_KP))
        is_artic = isinstance(object_mesh, (list, tuple))
        stride = min(int(st.topo_stride), 2) if is_artic else int(st.topo_stride)
        if stride <= 1 or T_s <= 1:
            for t in range(T_s):
                A[t] = laplacian_topology(pts[t], st.exp_decay_k)[:, :N_KP]
            delaunay_frames = T_s
        else:
            far_stride = 2 * stride
            kfs = [0]
            last_kf = 0
            disp_tol = min(float(st.topo_disp_tol), 0.004) if is_artic else float(st.topo_disp_tol)
            disp_tol_sq = disp_tol ** 2
            far_tol_sq = max(4.0 * disp_tol_sq, 0.020 ** 2)
            for t in range(1, T_s):
                now_near = near_frame is None or bool(near_frame[t])
                was_near = near_frame is None or bool(near_frame[last_kf])
                is_near = now_near or was_near
                cur_stride = stride if is_near else far_stride
                need = (t - last_kf) >= cur_stride or (now_near and not was_near)
                if not need and disp_tol_sq > 0.0:
                    diff_kf = pts[t] - pts[last_kf]
                    tol2 = disp_tol_sq if is_near else far_tol_sq
                    need = float(np.max(np.sum(diff_kf * diff_kf, axis=-1))) > tol2
                if need:
                    kfs.append(t)
                    last_kf = t
            for t_s, t_e in zip(kfs, kfs[1:] + [T_s], strict=True):
                Lm_kf, (indptr, j) = laplacian_topology(pts[t_s], st.exp_decay_k, return_neighbors=True)
                A[t_s] = Lm_kf[:, :N_KP]
                if t_e > t_s + 1:
                    pts_sub = pts[t_s + 1 : t_e]
                    deg = np.diff(indptr)
                    i_edge = np.repeat(np.arange(n_all), deg)
                    d_sub = pts_sub[:, j] - pts_sub[:, i_edge]
                    w_sub = np.exp(-st.exp_decay_k * np.sqrt(np.sum(d_sub * d_sub, axis=-1)))
                    has = deg > 0
                    if has.all():
                        row_sub = np.add.reduceat(w_sub, indptr[:-1], axis=1)
                    else:
                        row_sub = np.zeros((t_e - t_s - 1, n_all))
                        nz_rows = np.flatnonzero(has)
                        if len(nz_rows):
                            row_sub[:, nz_rows] = np.add.reduceat(w_sub, indptr[:-1][nz_rows], axis=1)
                    kp_e = j < N_KP
                    ik, jk = i_edge[kp_e], j[kp_e]
                    A[t_s + 1 : t_e, ik, jk] = -w_sub[:, kp_e] / np.where(row_sub[:, ik] > 1e-6, row_sub[:, ik], 1.0)
                    has_kp = np.flatnonzero(has[:N_KP])
                    A[t_s + 1 : t_e, has_kp, has_kp] = 1.0
            delaunay_frames = len(kfs)
        AtA = np.swapaxes(A, 1, 2) @ A
        AtC = -(AtA @ lm)
        topo_s = time.perf_counter() - t0
        eq = np.asarray(parts.equations, np.float64)
        P_real, H_eq = eq.shape[:2]
        P_pad = _pad_parts_bucket(P_real)
        R_in_T = np.swapaxes(R_in, -1, -2)
        Rp, tp = parts.rotations[idx_sl], parts.origins[idx_sl]
        if getattr(parts, "per_part", False):
            R_rel = R_in_T[:, None] @ Rp
            n_palm = eq[None, :, :, :3] @ np.swapaxes(R_rel, -1, -2)
            d_loc = np.einsum("tpij,tpi->tpj", Rp, o_in[:, None] - tp)
            b_off = (eq[None, :, :, :3] @ d_loc[..., None])[..., 0]
        else:
            R_rel = R_in_T @ Rp
            eq_flat_T = eq[:, :, :3].reshape(-1, 3).T
            n_palm = (R_rel @ eq_flat_T).swapaxes(1, 2).reshape(T_s, P_real, H_eq, 3)
            d_loc = np.einsum("tij,ti->tj", Rp, o_in - tp)
            b_off = (d_loc @ eq_flat_T).reshape(T_s, P_real, H_eq)
        b_palm = eq[None, ..., 3] + b_off
        b_palm = np.where(eq[None, ..., 3] <= -1e3 + 1e-9, -1e3, b_palm)
        planes = np.zeros((T_s, P_pad, H_eq, 4))
        planes[..., 3] = -1e3
        planes[:, :P_real, :, :3], planes[:, :P_real, :, 3] = n_palm, b_palm
        part_ok = np.zeros((T_s, P_pad))
        part_ok[:, :P_real] = 1.0
        widths = np.full((T_s, P_pad, H_eq), np.inf)
        widths[:, :P_real] = parts.plane_widths[None]
        s1_iters = np.where(first > 0, int(st.warmup_iters_first), int(st.warmup_iters)).astype(np.int32)
        s2_iters = np.where(first > 0, int(st.iters_first), int(st.iters)).astype(np.int32)
        is_smooth = np.zeros(T_s, dtype=bool)
        it_sm = int(getattr(st, "iters_smooth", 0))
        if it_sm > 0 and T_s > 1:
            dkp = np.max(np.sqrt(np.sum((lm[1:] - lm[:-1]) ** 2, axis=-1)), axis=1)
            if len(obj_local):
                near_obj = np.sum(obj[1:] ** 2, axis=-1) < 0.25 ** 2
                dobj_sq = np.where(near_obj, np.sum((obj[1:] - obj[:-1]) ** 2, axis=-1), 0.0)
                dobj = np.sqrt(np.max(dobj_sq, axis=1))
                dstep = np.maximum(dkp, dobj)
            else:
                dstep = dkp
            sm_mask = dstep < float(getattr(st, "smooth_disp_tol", 0.008))
            is_smooth[1:] = sm_mask
            s2_iters[1:] = np.where(sm_mask, it_sm, s2_iters[1:])
        fr = {"AtA": AtA, "AtC": AtC, "d_src": d_src, "planes": planes, "part_ok": part_ok, "widths": widths,
              "first": first, "w_smooth": w_smooth, "s1_iters": s1_iters, "s2_iters": s2_iters, "is_smooth": is_smooth}
        return {"fr": fr, "R_in": R_in_full, "o_in": o_in_full, "active_idx": active_idx,
                "obj_local": obj_local, "topology_s": topo_s, "landmarks_palm": lm, "object_palm": obj,
                "idle": False, "delaunay_frames": delaunay_frames}

    def object_sample_sets(self, keypoints: np.ndarray, object_mesh: Any, object_poses: np.ndarray) -> list[tuple]:
        """The object samples of a clip, as :meth:`frame_data` draws them: ``[(local [n, 3], poses [T, 4, 4])]``
        per rigid body (one entry for a rigid object)."""
        st = self.settings
        L = np.asarray(keypoints, np.float64)
        T = len(L)
        if isinstance(object_mesh, (list, tuple)):
            bodies = list(object_mesh)
            area = np.array([float(b.mesh.area) for b in bodies])
            share = st.object_samples * area / area.sum()
            counts = np.floor(share).astype(int)
            counts[np.argsort(-(share - counts))[: st.object_samples - counts.sum()]] += 1
            out = []
            for b, n in zip(bodies, counts, strict=True):
                if n == 0:
                    continue
                P = np.asarray(b.poses, np.float64).reshape(T, 4, 4)
                tips = np.einsum("tnj,tjk->tnk", L[:, FINGERTIPS] - P[:, None, :3, 3], P[:, :3, :3]).reshape(-1, 3)
                out.append((sample_object_points(b.mesh, tips, int(n), st.sampler_seed, st.sampler_sigma,
                                                 st.sampler_alpha), P))
            return out
        P = np.asarray(object_poses, np.float64).reshape(T, 4, 4)
        tips = np.einsum("tnj,tjk->tnk", L[:, FINGERTIPS] - P[:, None, :3, 3], P[:, :3, :3]).reshape(-1, 3)
        return [(sample_object_points(object_mesh, tips, st.object_samples, st.sampler_seed, st.sampler_sigma,
                                      st.sampler_alpha), P)]

    @staticmethod
    def part_planes(parts: Any, R_in: np.ndarray, o_in: np.ndarray, frames: np.ndarray) -> dict:
        """The convex parts' planes, part mask and plane widths of ``frames`` in the frames ``(R_in, o_in)``
        (one per entry of ``frames``), padded to a power-of-two part count (:meth:`frame_data`'s)."""
        eq = np.asarray(parts.equations, np.float64)
        P_real, H_eq = eq.shape[:2]
        P_pad = 1 << int(math.ceil(math.log2(max(P_real, 1))))
        Rp, tp = parts.rotations[frames], parts.origins[frames]
        R_in_T = np.swapaxes(R_in, -1, -2)
        n = len(frames)
        if getattr(parts, "per_part", False):
            R_rel = R_in_T[:, None] @ Rp
            n_palm = eq[None, :, :, :3] @ np.swapaxes(R_rel, -1, -2)
            d_loc = np.einsum("tpij,tpi->tpj", Rp, o_in[:, None] - tp)
            b_off = (eq[None, :, :, :3] @ d_loc[..., None])[..., 0]
        else:
            R_rel = R_in_T @ Rp
            eq_T = eq[:, :, :3].reshape(-1, 3).T
            n_palm = (R_rel @ eq_T).swapaxes(1, 2).reshape(n, P_real, H_eq, 3)
            d_loc = np.einsum("tij,ti->tj", Rp, o_in - tp)
            b_off = (d_loc @ eq_T).reshape(n, P_real, H_eq)
        planes = np.zeros((n, P_pad, H_eq, 4))
        planes[..., 3] = -1e3
        planes[:, :P_real, :, :3] = n_palm
        planes[:, :P_real, :, 3] = np.where(eq[None, ..., 3] <= -1e3 + 1e-9, -1e3, eq[None, ..., 3] + b_off)
        part_ok = np.zeros((n, P_pad))
        part_ok[:, :P_real] = 1.0
        widths = np.full((n, P_pad, H_eq), np.inf)
        widths[:, :P_real] = parts.plane_widths[None]
        return {"planes": planes, "part_ok": part_ok, "widths": widths}

    def root_origins(self, keypoints: np.ndarray, R_in: np.ndarray) -> np.ndarray:
        """``o_in [T, 3]``: the robot root's origin for the frames ``R_in``: the wrist keypoint, less the
        offset of the keypoint-0 frame on the root (zero when keypoint 0 is the root link)."""
        o_in = np.asarray(keypoints, np.float64)[:, 0].copy()
        if self.root_kp0.any():
            o_in -= np.asarray(R_in, np.float64) @ self.root_kp0
        return o_in

    def keypoint_palm_frames(self, keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(R_in [T, 3, 3], o_in [T, 3])``: the keypoints' palm frames composed with the robot's alignment."""
        L = np.asarray(keypoints, np.float64)
        R_in = palm_frames(L - L[:, :1]) @ OPERATOR2MANO_RIGHT @ self.align
        return R_in, self.root_origins(L, R_in)

    def _frame_subset(self, keypoints: np.ndarray, object_mesh: Any, object_poses: np.ndarray, parts: Any,
                      fps: float, palm_frame: tuple[np.ndarray, np.ndarray] | None,
                      frames: np.ndarray | None, samples: list[tuple] | None,
                      reuse_edges: list | None = None) -> dict:
        st = self.settings
        L = np.asarray(keypoints, np.float64)
        T = len(L)
        idx = np.arange(T) if frames is None else np.asarray(frames, np.int64)
        F = len(idx)
        R_all, o_all = self.keypoint_palm_frames(L[idx]) if palm_frame is None else (palm_frame[0][idx], palm_frame[1][idx])
        R_in, o_in = np.asarray(R_all, np.float64), np.asarray(o_all, np.float64)
        lm = np.einsum("tnj,tjk->tnk", L[idx] - o_in[:, None], R_in)
        samples = self.object_sample_sets(L, object_mesh, object_poses) if samples is None else samples
        obj_local = np.concatenate([loc for loc, _ in samples])
        obj_world = np.concatenate([((loc @ np.swapaxes(P[idx, :3, :3], -1, -2)) + P[idx, None, :3, 3])
                                    for loc, P in samples], 1)
        obj = (obj_world - o_in[:, None]) @ R_in
        pts = np.concatenate([lm, obj], 1)
        t0 = time.perf_counter()
        if reuse_edges:
            edge_t = np.array([et for et, _, _ in reuse_edges], np.int64)
            pos = np.clip(np.searchsorted(edge_t, idx, side="right") - 1, 0, len(reuse_edges) - 1)
            A = np.zeros((F, pts.shape[1], N_KP))
            for g in np.unique(pos):
                sel = pos == g
                _, indptr, j = reuse_edges[int(g)]
                A[sel] = _edge_laplacians(pts[sel], indptr, j, st.exp_decay_k, N_KP)
            n_delaunay, edges = 0, reuse_edges
        else:
            A, n_delaunay, edges = strided_topology(
                pts, st.exp_decay_k, st.topology_stride, idx, cols=N_KP,
                span=st.topology_span, disp_tol=st.topology_disp_tol, return_edges=True)
        AtA = np.swapaxes(A, 1, 2) @ A
        AtC = -(AtA @ lm)
        topo_s = time.perf_counter() - t0
        e = lm[:, CHAIN_EDGES[:, 1]] - lm[:, CHAIN_EDGES[:, 0]]
        gap = np.diff(idx, prepend=idx[0] - 1).astype(np.float64)
        first = (np.arange(F) == 0).astype(np.float64)
        is_smooth = np.zeros(F, dtype=bool)
        is_clean_step = np.zeros(F, dtype=bool)
        if st.iters_smooth > 0 and F > 1:
            dkp = np.max(np.sqrt(np.sum((lm[1:] - lm[:-1]) ** 2, axis=-1)), axis=1)
            if len(obj_local):
                near_obj = np.sum(obj[1:] ** 2, axis=-1) < 0.25 ** 2
                dobj = np.sqrt(np.max(np.where(near_obj, np.sum((obj[1:] - obj[:-1]) ** 2, axis=-1), 0.0), axis=1))
                dstep = np.maximum(dkp, dobj)
            else:
                dstep = dkp
            is_smooth[1:] = (gap[1:] == 1.0) & (dstep < float(st.smooth_disp_tol))
            is_clean_step[1:] = (gap[1:] == 1.0) & (dstep < 0.008)
        fr = {"AtA": AtA, "AtC": AtC, "d_src": e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-12),
              **self.part_planes(parts, R_in, o_in, idx),
              "first": first, "is_smooth": is_smooth, "is_clean_step": is_clean_step,
              "w_smooth": st.smooth_weight * (st.reference_fps / float(fps)) ** 2 / gap ** 2}
        return {"fr": fr, "R_in": R_in, "o_in": o_in, "obj_local": obj_local, "topology_s": topo_s,
                "landmarks_palm": lm, "object_palm": obj, "frames": idx, "delaunay_frames": n_delaunay,
                "delaunay_edges": edges}

    # ------------------------------------------------------------------ compiled scan
    @staticmethod
    def _engine_settings_key(st: InteractionMeshSettings) -> tuple[Any, ...]:
        return (
            st.laplacian_weight, st.smooth_weight, st.warmup_weight, st.pose_prior_weight,
            st.wrist_t_weight, st.wrist_r_weight, st.wrist_t_limit, st.wrist_r_limit,
            st.step_size, st.convergence, st.qp_tol, st.row_penalty, st.pen_tolerance, st.pen_query,
            st.parts_per_link, st.clusters_checked, st.rows_per_part, st.max_pen_rows,
            st.max_self_rows, st.exit_plane_depth, st.self_margin, st.self_tolerance, st.self_band,
            getattr(st, "qp_ruiz", True), int(getattr(st, "iters_far", 0)),
            int(getattr(st, "iters_smooth_clean", 0)),
        )

    def _engine(self, P: int, H: int, st: InteractionMeshSettings | None = None):
        st = self.settings if st is None else st
        key = ("im", self._engine_settings_key(st), P, H)
        eng = self._compiled.lookup(key)
        if eng is not None:
            return eng
        self._compiled.make_room()
        import elastiqp.jax as eqp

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
        ruiz_flag = bool(getattr(st, "qp_ruiz", True))
        lix_grid = jnp.arange(Lc)[:, None, None]
        lix_col = jnp.arange(Lc)[:, None]

        def kin(q):
            R = euler_xyz(q[3:6])
            x = jnp.concatenate([q[:3], rmat_to_quat(R), q[6:]])
            P, Jv, Jw, O = fm.kin(x)
            c, s_ = jnp.cos(q[3:6]), jnp.sin(q[3:6])
            ax1 = jnp.array([0.0, c[0], s_[0]])
            ax2 = jnp.array([s_[1], -s_[0] * c[1], c[0] * c[1]])
            E = R.T @ jnp.stack([jnp.array([1.0, 0.0, 0.0]), ax1, ax2], 1)
            JvB = Jv.at[:, :, 3:6].set(Jv[:, :, 3:6] @ E)
            JwB = Jw.at[:, :, 3:6].set(Jw[:, :, 3:6] @ E)

            def jpt(l, p):
                return JvB[l] - skew(p - O[l]) @ JwB[l]

            return P, jpt, JvB, JwB, O

        def plane_values(X, pl):
            x, n = X[:, :, :, None, :], pl[:, :, None, :, :]
            return x[..., 0] * n[..., 0] + x[..., 1] * n[..., 1] + x[..., 2] * n[..., 2] + n[..., 3]

        def deepest(V, mask, wd, hc, c_out):
            vfull = jnp.max(V, -1)

            def general(_):
                hfull = jnp.argmax(V, -1)
                w = jnp.take_along_axis(jnp.broadcast_to(wd[:, :, None], V.shape), hfull[..., None], -1)[..., 0]
                hl = jnp.broadcast_to(hc[:, :, None, None], V.shape[:3] + (1,))
                vlink = jnp.take_along_axis(V, hl, -1)[..., 0]
                use = (-vfull > st.exit_plane_depth * w) & c_out[:, :, None] & (st.exit_plane_depth > 0)
                v = jnp.where(use, vlink, vfull)
                h = jnp.where(use, hc[:, :, None], hfull)
                val, j = smallest(jnp.where(mask, v, jnp.inf), M)
                return val, j, jnp.take_along_axis(h, j, -1)

            def no_exit(_):
                val, j = smallest(jnp.where(mask, vfull, jnp.inf), M)
                rows = jnp.take_along_axis(V, j[..., None], 2)
                return val, j, jnp.argmax(rows, -1)

            if not st.exit_plane_depth > 0:
                return no_exit(None)
            may_exit = jnp.any((-vfull > st.exit_plane_depth * jnp.min(wd, -1)[:, :, None]) & c_out[:, :, None])
            return jax.lax.cond(may_exit, general, no_exit, None)

        def select_full(Pq, fr):
            planes = fr["planes"]
            T_l = Pq[col_link]
            R_l, t_l = T_l[:, :3, :3], T_l[:, :3, 3]
            cw = (
                R_l[:, :, 0] * col_center[:, 0:1]
                + R_l[:, :, 1] * col_center[:, 1:2]
                + R_l[:, :, 2] * col_center[:, 2:3]
                + t_l
            )
            raw_vb = (cw @ planes[..., :3].reshape(P * H, 3).T).reshape(Lc, P, H) + planes[..., 3][None]
            vb = jnp.max(raw_vb, -1) - col_radius[:, None]
            vb = jnp.where(fr["part_ok"][None] > 0, vb, jnp.inf)
            vb_k, pid = smallest(vb, K)
            near = jnp.any(vb_k < st.pen_query)
            pl = planes[pid]
            vc = raw_vb[lix_col, pid]
            hc, c_out = jnp.argmax(vc, -1), jnp.max(vc, -1) > 0
            wd = fr["widths"][pid]

            def samples(_):
                if n_cl > 0:
                    Xc = (
                        R_l[:, None, :, 0] * cl_center[:, :, 0:1]
                        + R_l[:, None, :, 1] * cl_center[:, :, 1:2]
                        + R_l[:, None, :, 2] * cl_center[:, :, 2:3]
                        + t_l[:, None, :]
                    )
                    Vc = jnp.max(plane_values(Xc[:, None], pl), -1)
                    Vc = jnp.where(cl_radius[:, None] >= 0, Vc - cl_radius[:, None], jnp.inf)
                    _, cid = smallest(Vc, n_cl)
                    cand = cl_mem[lix_grid, cid].reshape(Lc, K, -1)
                    cmask = cl_mask[lix_grid, cid].reshape(Lc, K, -1)
                    pts_l = cl_local[lix_grid, cid].reshape(Lc, K, -1, 3)
                    Xs = (
                        R_l[:, None, None, :, 0] * pts_l[..., 0:1]
                        + R_l[:, None, None, :, 1] * pts_l[..., 1:2]
                        + R_l[:, None, None, :, 2] * pts_l[..., 2:3]
                        + t_l[:, None, None, :]
                    )
                    V = plane_values(Xs, pl)
                    val, j, h_idx = deepest(V, cmask, wd, hc, c_out)
                    s_idx = jnp.take_along_axis(cand, j, -1)
                else:
                    X = (
                        R_l[:, None, :, 0] * col_local[:, :, 0:1]
                        + R_l[:, None, :, 1] * col_local[:, :, 1:2]
                        + R_l[:, None, :, 2] * col_local[:, :, 2:3]
                        + t_l[:, None, :]
                    )
                    V = jnp.swapaxes(
                        X[:, :, None, 0:1] * pl[:, None, :, :, 0]
                        + X[:, :, None, 1:2] * pl[:, None, :, :, 1]
                        + X[:, :, None, 2:3] * pl[:, None, :, :, 2]
                        + pl[:, None, :, :, 3],
                        1,
                        2,
                    )
                    val, j, h_idx = deepest(V, jnp.broadcast_to(col_mask[:, None], V.shape[:3]), wd, hc, c_out)
                    s_idx = j
                nrm = jnp.take_along_axis(pl[:, :, None, :, :3], h_idx[..., None, None], 3)[..., 0, :]
                return s_idx, val, nrm

            def no_samples(_):
                return jnp.zeros((Lc, K, M), jnp.int64), jnp.zeros((Lc, K, M)), jnp.zeros((Lc, K, M, 3))

            s_idx, val, nrm = jax.lax.cond(near, samples, no_samples, None)
            ok = (vb_k < st.pen_query)[..., None] & (val < st.pen_query)
            return dict(s_idx=s_idx, val=val, nrm=nrm, ok=ok, near=near)

        def frame_broadphase(Pq, fr):
            planes = fr["planes"]
            T_l = Pq[col_link]
            R_l, t_l = T_l[:, :3, :3], T_l[:, :3, 3]
            cw = (
                R_l[:, :, 0] * col_center[:, 0:1]
                + R_l[:, :, 1] * col_center[:, 1:2]
                + R_l[:, :, 2] * col_center[:, 2:3]
                + t_l
            )
            raw_vb = (cw @ planes[..., :3].reshape(P * H, 3).T).reshape(Lc, P, H) + planes[..., 3][None]
            vb = jnp.where(fr["part_ok"][None] > 0, jnp.max(raw_vb, -1) - col_radius[:, None], jnp.inf)
            vb_k, pid = smallest(vb, K)
            near = jnp.any(vb_k < st.pen_query + 0.012)
            pl = planes[pid]

            def get_cid(_):
                Xc = (
                    R_l[:, None, :, 0] * cl_center[:, :, 0:1]
                    + R_l[:, None, :, 1] * cl_center[:, :, 1:2]
                    + R_l[:, None, :, 2] * cl_center[:, :, 2:3]
                    + t_l[:, None, :]
                )
                Vc = jnp.max(plane_values(Xc[:, None], pl), -1)
                Vc = jnp.where(cl_radius[:, None] >= 0, Vc - cl_radius[:, None], jnp.inf)
                _, cid = smallest(Vc, n_cl)
                return cid

            cid = (
                jax.lax.cond(near, get_cid, lambda _: jnp.zeros((Lc, K, n_cl), jnp.int64), None)
                if n_cl > 0
                else jnp.zeros((Lc, K, 0), jnp.int64)
            )
            Tc = Pq[cap_link]
            Rc, tc = Tc[:, :3, :3], Tc[:, :3, 3]
            p0 = Rc[:, :, 0] * cap_p0[:, 0:1] + Rc[:, :, 1] * cap_p0[:, 1:2] + Rc[:, :, 2] * cap_p0[:, 2:3] + tc
            p1 = Rc[:, :, 0] * cap_p1[:, 0:1] + Rc[:, :, 1] * cap_p1[:, 1:2] + Rc[:, :, 2] * cap_p1[:, 2:3] + tc
            sa, tb = segment_params(p0[ci], p1[ci], p0[cj], p1[cj])
            pa = p0[ci] + sa[:, None] * (p1[ci] - p0[ci])
            pb = p0[cj] + tb[:, None] * (p1[cj] - p0[cj])
            dist = jnp.sqrt(jnp.sum((pa - pb) ** 2, -1) + 1e-24)
            phi = dist - cap_r[ci] - cap_r[cj] - 2.0 * st.self_margin
            near_self = jnp.any(phi < st.self_band + 0.010)
            srows = (
                jax.lax.top_k(-phi, n_self_qp)[1].astype(jnp.int64)
                if n_self_qp < n_self
                else jnp.arange(n_self, dtype=jnp.int64)
            )
            return dict(pid=pid, cid=cid, near=near, srows=srows, near_self=near_self)

        def select_cached(Pq, fr, bp):
            planes = fr["planes"]
            pid = bp["pid"]
            pl = planes[pid]
            wd = fr["widths"][pid]
            T_l = Pq[col_link]
            R_l, t_l = T_l[:, :3, :3], T_l[:, :3, 3]

            def samples(_):
                cw = (
                    R_l[:, :, 0] * col_center[:, 0:1]
                    + R_l[:, :, 1] * col_center[:, 1:2]
                    + R_l[:, :, 2] * col_center[:, 2:3]
                    + t_l
                )
                vc = jnp.einsum("lkd,lkhd->lkh", jnp.broadcast_to(cw[:, None], (Lc, K, 3)), pl[..., :3]) + pl[..., 3]
                vb_k = jnp.max(vc, -1) - col_radius[:, None]
                hc, c_out = jnp.argmax(vc, -1), jnp.max(vc, -1) > 0
                if n_cl > 0:
                    cid = bp["cid"]
                    cand = cl_mem[lix_grid, cid].reshape(Lc, K, -1)
                    cmask = cl_mask[lix_grid, cid].reshape(Lc, K, -1)
                    pts_l = cl_local[lix_grid, cid].reshape(Lc, K, -1, 3)
                    Xs = (
                        R_l[:, None, None, :, 0] * pts_l[..., 0:1]
                        + R_l[:, None, None, :, 1] * pts_l[..., 1:2]
                        + R_l[:, None, None, :, 2] * pts_l[..., 2:3]
                        + t_l[:, None, None, :]
                    )
                    V = plane_values(Xs, pl)
                    val, j, h_idx = deepest(V, cmask, wd, hc, c_out)
                    s_idx = jnp.take_along_axis(cand, j, -1)
                else:
                    X = (
                        R_l[:, None, :, 0] * col_local[:, :, 0:1]
                        + R_l[:, None, :, 1] * col_local[:, :, 1:2]
                        + R_l[:, None, :, 2] * col_local[:, :, 2:3]
                        + t_l[:, None, :]
                    )
                    V = jnp.swapaxes(
                        X[:, :, None, 0:1] * pl[:, None, :, :, 0]
                        + X[:, :, None, 1:2] * pl[:, None, :, :, 1]
                        + X[:, :, None, 2:3] * pl[:, None, :, :, 2]
                        + pl[:, None, :, :, 3],
                        1,
                        2,
                    )
                    val, j, h_idx = deepest(V, jnp.broadcast_to(col_mask[:, None], V.shape[:3]), wd, hc, c_out)
                    s_idx = j
                nrm = jnp.take_along_axis(pl[:, :, None, :, :3], h_idx[..., None, None], 3)[..., 0, :]
                ok = (vb_k < st.pen_query)[..., None] & (val < st.pen_query)
                return s_idx, val, nrm, ok, jnp.any(ok)

            def no_samples(_):
                return (
                    jnp.zeros((Lc, K, M), jnp.int64),
                    jnp.zeros((Lc, K, M)),
                    jnp.zeros((Lc, K, M, 3)),
                    jnp.zeros((Lc, K, M), bool),
                    jnp.zeros((), bool),
                )

            s_idx, val, nrm, ok, near_step = jax.lax.cond(bp["near"], samples, no_samples, None)
            return dict(s_idx=s_idx, val=val, nrm=nrm, ok=ok, near=near_step)

        def keypoints(Pq, jpt):
            kp = Pq[kp_link][:, :3, 3]
            Jkp = jpt(kp_link, kp)
            R0 = Pq[0][:3, :3]
            e = (kp[e1] - kp[e0]) @ R0
            dJ = Jkp[e1] - Jkp[e0]
            Je = (
                R0[0, :, None] * dJ[:, 0:1, :]
                + R0[1, :, None] * dJ[:, 1:2, :]
                + R0[2, :, None] * dJ[:, 2:3, :]
            ).at[:, :, :6].set(0.0)
            n = jnp.sqrt(jnp.sum(e * e, -1) + 1e-24)
            d = e / n[:, None]
            d_Je = jnp.sum(d[:, :, None] * Je, axis=1)
            Jd = (Je - d[:, :, None] * d_Je[:, None, :]) / n[:, None, None]
            return kp, d, Jkp, Jd

        def build(q, q_prev, fr, bp, w_bone, w_lap, w_self):
            Pq, jpt, JvB, JwB, O = kin(q)
            sel = select_full(Pq, fr) if bp is None else select_cached(Pq, fr, bp)
            kp, d, Jkp, Jd = keypoints(Pq, jpt)
            rb = edge_w * (d - fr["d_src"]).reshape(-1)
            Jb = edge_w * Jd.reshape(-1, nq)
            Jk = jnp.moveaxis(Jkp, 1, 0)
            AtA_Jk = fr["AtA"][None] @ Jk
            Hl = Jk[0].T @ AtA_Jk[0] + Jk[1].T @ AtA_Jk[1] + Jk[2].T @ AtA_Jk[2]
            res_l = fr["AtA"] @ kp + fr["AtC"]
            cl = Jk[0].T @ res_l[:, 0] + Jk[1].T @ res_l[:, 1] + Jk[2].T @ res_l[:, 2]
            ws = fr["w_smooth"]
            Hm = w_bone * Jb.T @ Jb + w_lap * Hl + jnp.diag(ws + wrist_w + 1e-12)
            c = w_bone * Jb.T @ rb + w_lap * cl + ws * (q - q_prev) + wrist_w * q
            okp = sel["ok"].reshape(n_pen)
            hp = jnp.where(okp, (sel["val"] + st.pen_tolerance).reshape(n_pen), 1.0)
            if n_pen_qp < n_pen:
                _, rows = jax.lax.top_k(-hp, n_pen_qp)
                hp, okp = hp[rows], okp[rows]
            else:
                rows = jnp.arange(n_pen)

            def pen_rows(_):
                lr = rows // (K * M)
                ll = col_link[lr]
                T_r = Pq[ll]
                pts_r = col_local[lr, sel["s_idx"].reshape(n_pen)[rows]]
                X = (
                    T_r[:, :3, 0] * pts_r[:, 0:1]
                    + T_r[:, :3, 1] * pts_r[:, 1:2]
                    + T_r[:, :3, 2] * pts_r[:, 2:3]
                    + T_r[:, :3, 3]
                )
                n_r = sel["nrm"].reshape(n_pen, 3)[rows]
                cn_r = jnp.cross(X - O[ll], n_r)
                Gp = -(
                    jnp.sum(n_r[:, :, None] * JvB[ll], axis=1)
                    + jnp.sum(cn_r[:, :, None] * JwB[ll], axis=1)
                )
                return jnp.where(okp[:, None], Gp, 0.0)

            Gp = jax.lax.cond(sel["near"], pen_rows, lambda _: jnp.zeros((len(rows), nq)), None)

            def eval_self(_):
                if bp is not None:
                    srows = bp["srows"]
                    ci_s, cj_s = ci[srows], cj[srows]
                    la, lb_ = cap_link[ci_s], cap_link[cj_s]
                    Ta, Tb = Pq[la], Pq[lb_]
                    pa0 = Ta[:, :3, 0] * cap_p0[ci_s, 0:1] + Ta[:, :3, 1] * cap_p0[ci_s, 1:2] + Ta[:, :3, 2] * cap_p0[ci_s, 2:3] + Ta[:, :3, 3]
                    pa1 = Ta[:, :3, 0] * cap_p1[ci_s, 0:1] + Ta[:, :3, 1] * cap_p1[ci_s, 1:2] + Ta[:, :3, 2] * cap_p1[ci_s, 2:3] + Ta[:, :3, 3]
                    pb0 = Tb[:, :3, 0] * cap_p0[cj_s, 0:1] + Tb[:, :3, 1] * cap_p0[cj_s, 1:2] + Tb[:, :3, 2] * cap_p0[cj_s, 2:3] + Tb[:, :3, 3]
                    pb1 = Tb[:, :3, 0] * cap_p1[cj_s, 0:1] + Tb[:, :3, 1] * cap_p1[cj_s, 1:2] + Tb[:, :3, 2] * cap_p1[cj_s, 2:3] + Tb[:, :3, 3]
                    sa, tb = segment_params(pa0, pa1, pb0, pb1)
                    pa_q = pa0 + sa[:, None] * (pa1 - pa0)
                    pb_q = pb0 + tb[:, None] * (pb1 - pb0)
                    diff_q = pa_q - pb_q
                    dist_q = jnp.sqrt(jnp.sum(diff_q * diff_q, -1) + 1e-24)
                    phi = dist_q - cap_r[ci_s] - cap_r[cj_s] - 2.0 * st.self_margin
                    oks_q = phi < st.self_band
                    any_s = jnp.any(oks_q)
                    hs_q = jnp.where(oks_q, phi + st.self_tolerance, 1.0)
                else:
                    Tc = Pq[cap_link]
                    Rc, tc = Tc[:, :3, :3], Tc[:, :3, 3]
                    p0 = Rc[:, :, 0] * cap_p0[:, 0:1] + Rc[:, :, 1] * cap_p0[:, 1:2] + Rc[:, :, 2] * cap_p0[:, 2:3] + tc
                    p1 = Rc[:, :, 0] * cap_p1[:, 0:1] + Rc[:, :, 1] * cap_p1[:, 1:2] + Rc[:, :, 2] * cap_p1[:, 2:3] + tc
                    sa, tb = segment_params(p0[ci], p1[ci], p0[cj], p1[cj])
                    pa = p0[ci] + sa[:, None] * (p1[ci] - p0[ci])
                    pb = p0[cj] + tb[:, None] * (p1[cj] - p0[cj])
                    diff = pa - pb
                    dist = jnp.sqrt(jnp.sum(diff * diff, -1) + 1e-24)
                    phi = dist - cap_r[ci] - cap_r[cj] - 2.0 * st.self_margin
                    oks = phi < st.self_band
                    any_s = jnp.any(oks)
                    hs_all = jnp.where(oks, phi + st.self_tolerance, 1.0)
                    if n_self_qp < n_self:
                        _, srows = jax.lax.top_k(-hs_all, n_self_qp)
                        hs_q, oks_q, diff_q, dist_q, pa_q, pb_q, la, lb_ = (
                            hs_all[srows], oks[srows], diff[srows], dist[srows], pa[srows], pb[srows],
                            cap_link[ci][srows], cap_link[cj][srows],
                        )
                    else:
                        hs_q, oks_q, diff_q, dist_q, pa_q, pb_q, la, lb_ = (
                            hs_all, oks, diff, dist, pa, pb, cap_link[ci], cap_link[cj]
                        )

                def self_j(_):
                    nh = diff_q / dist_q[:, None]
                    cna = jnp.cross(pa_q - O[la], nh)
                    cnb = jnp.cross(pb_q - O[lb_], nh)
                    Gs_raw = -(
                        jnp.sum(nh[:, :, None] * (JvB[la] - JvB[lb_]), axis=1)
                        + jnp.sum(cna[:, :, None] * JwB[la] - cnb[:, :, None] * JwB[lb_], axis=1)
                    )
                    return jnp.where(oks_q[:, None], Gs_raw, 0.0)

                Gs_q = jax.lax.cond(any_s, self_j, lambda _: jnp.zeros((n_self_qp, nq)), None)
                return Gs_q, hs_q, any_s

            self_gate = (w_self > 0) & (bp["near_self"] if bp is not None else True)
            Gs, hs, any_self = jax.lax.cond(
                self_gate,
                eval_self,
                lambda _: (jnp.zeros((n_self_qp, nq)), jnp.ones(n_self_qp), jnp.zeros((), bool)),
                None,
            )
            lb = jnp.maximum(-st.step_size, lo - q)
            ub = jnp.minimum(st.step_size, hi - q)
            sel = {**sel, "any_self": any_self}
            return Hm, c, jnp.concatenate([Gp, Gs]), jnp.concatenate([hp, hs]), lb, ub, sel

        pen = jnp.concatenate([jnp.full(n_pen_qp + n_self_qp, st.row_penalty), jnp.full(2 * nq, 1e3 * st.row_penalty)])
        iters_far = int(getattr(st, "iters_far", 0))
        eye_nq_b = jnp.eye(nq, dtype=bool)

        def solve_box(H_mat, c_vec, lo_b, hi_b):
            x = jnp.clip(-jnp.linalg.solve(H_mat, c_vec), lo_b, hi_b)
            clamped = (x <= lo_b + 1e-12) | (x >= hi_b - 1e-12)

            def refine(_):
                free = ~clamped
                x_fix = jnp.where(clamped, x, 0.0)
                H_red = jnp.where(free[:, None] & free[None, :], H_mat, jnp.where(eye_nq_b, 1.0, 0.0))
                rhs = jnp.where(free, -(c_vec + H_mat @ x_fix), x_fix)
                return jnp.clip(jnp.linalg.solve(H_red, rhs), lo_b, hi_b)

            x = jax.lax.cond(jnp.any(clamped), refine, lambda _: x, None)
            g = H_mat @ x + c_vec
            kkt = jnp.all(
                jnp.where(
                    x <= lo_b + 1e-9,
                    g >= -st.qp_tol,
                    jnp.where(x >= hi_b - 1e-9, g <= st.qp_tol, jnp.abs(g) <= st.qp_tol),
                )
            )
            return x, kkt

        def qp_step(q, q_prev, fr, bp, w_bone, w_lap, w_self):
            Hm, c, G, h, lb, ub, sel = build(q, q_prev, fr, bp, w_bone, w_lap, w_self)
            Ga = jnp.concatenate([G, jnp.eye(nq), -jnp.eye(nq)])
            ha = jnp.concatenate([h, ub, -lb])

            def with_object(_):
                return eqp.solve(Hm, c, Ga, ha, penalty=pen, eps_abs=st.qp_tol, ruiz=ruiz_flag).x

            def without_object(_):
                def box_fast(_):
                    dq_b, kkt_b = solve_box(Hm, c, lb, ub)
                    return jax.lax.cond(
                        kkt_b,
                        lambda _: dq_b,
                        lambda _: eqp.solve(Hm, c, Ga[n_pen_qp:], ha[n_pen_qp:], penalty=pen[n_pen_qp:], eps_abs=st.qp_tol, ruiz=ruiz_flag).x,
                        None,
                    )

                return jax.lax.cond(
                    sel["any_self"],
                    lambda _: eqp.solve(Hm, c, Ga[n_pen_qp:], ha[n_pen_qp:], penalty=pen[n_pen_qp:], eps_abs=st.qp_tol, ruiz=ruiz_flag).x,
                    box_fast,
                    None,
                )

            return jnp.clip(jax.lax.cond(sel["near"], with_object, without_object, None), lb, ub), sel

        def loop(q0, q_prev, fr, bp, max_it, w_bone, w_lap, w_self):
            def cond(c):
                return (c[1] < max_it) & ~c[2]

            def body(c):
                q, i, _, _ = c
                dq, sel = qp_step(q, q_prev, fr, bp, w_bone, w_lap, w_self)
                qn = jnp.clip(q + dq, lo, hi)
                pen = -jnp.min(jnp.where(sel["ok"], sel["val"], jnp.inf))
                return qn, i + 1, jnp.linalg.norm(qn - q) < st.convergence, pen

            z = jnp.zeros(())
            q, n, _, pen = jax.lax.while_loop(cond, body, (q0, jnp.zeros((), jnp.int32), jnp.zeros((), bool), z))
            return q, n, pen

        def frame_near(Pq, fr):
            T_l = Pq[col_link]
            R_l, t_l = T_l[:, :3, :3], T_l[:, :3, 3]
            cw = (
                R_l[:, :, 0] * col_center[:, 0:1]
                + R_l[:, :, 1] * col_center[:, 1:2]
                + R_l[:, :, 2] * col_center[:, 2:3]
                + t_l
            )
            planes = fr["planes"]
            raw_vb = (cw @ planes[..., :3].reshape(P * H, 3).T).reshape(Lc, P, H) + planes[..., 3][None]
            vb = jnp.max(raw_vb, -1) - col_radius[:, None]
            vb = jnp.where(fr["part_ok"][None] > 0, vb, jnp.inf)
            return jnp.any(vb < st.pen_query + 0.010)

        it_clean = int(getattr(st, "iters_smooth_clean", 0))
        hoist_bp = not ruiz_flag
        bp_empty = (
            dict(
                pid=jnp.zeros((Lc, K), jnp.int64),
                cid=jnp.zeros((Lc, K, n_cl), jnp.int64),
                near=jnp.zeros((), bool),
                srows=jnp.zeros((n_self_qp,), jnp.int64),
                near_self=jnp.zeros((), bool),
            )
            if hoist_bp
            else None
        )

        def step(carry, fr):
            q_prev, prev_pen = carry
            first = fr["first"] > 0
            if hoist_bp:
                q1, n1, _ = jax.lax.cond(
                    fr["s1_iters"] > 0,
                    lambda _: loop(q_prev, q_prev, fr, bp_empty, fr["s1_iters"], st.warmup_weight, 0.0, 0.0),
                    lambda _: (q_prev, jnp.zeros((), jnp.int32), jnp.zeros(())),
                    None,
                )
                bp = frame_broadphase(kin(q1)[0], fr)
            else:
                q1, n1, _ = loop(q_prev, q_prev, fr, None, fr["s1_iters"], st.warmup_weight, 0.0, 0.0)
                bp = None
            s2_iters = fr["s2_iters"]
            if it_clean > 0:
                s2_iters = jnp.where(
                    fr["is_smooth"] & (prev_pen <= 5e-4),
                    jnp.minimum(s2_iters, jnp.int32(it_clean)),
                    s2_iters,
                )
            if iters_far > 0:
                is_near = (
                    bp["near"]
                    if bp is not None
                    else jax.lax.cond(first, lambda _: jnp.ones((), bool), lambda _: frame_near(kin(q1)[0], fr), None)
                )
                s2_iters = jnp.where(first, s2_iters, jnp.where(is_near, s2_iters, jnp.int32(iters_far)))
            q2, n2, pen = loop(q1, q_prev, fr, bp, s2_iters, st.pose_prior_weight,
                               st.laplacian_weight, 1.0)
            pen_clean = jnp.where(jnp.isfinite(pen), jnp.maximum(pen, 0.0), 0.0)
            return (q2, pen_clean), (q2, n1, n2, 1e3 * pen)

        q_home = jnp.clip(jnp.zeros(nq), lo, hi)
        rec_zero = (jnp.zeros_like(q_home), jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32), jnp.zeros(()))

        @jax.jit
        def chunk(carry, frs, mask):
            def f(c, inp):
                fr, mk = inp
                return jax.lax.cond(mk, lambda _: step(c, fr), lambda _: (c, rec_zero), None)

            return jax.lax.scan(f, carry, (frs, mask))

        eng = {"chunk": chunk, "q_home": (q_home, jnp.zeros(())), "nq": nq}
        self._compiled[key] = eng
        return eng

    def _frames_engine(self, P: int, H: int, wrist: bool = False):
        key = ("frames", P, H, bool(wrist))
        eng = self._compiled.lookup(key)
        if eng is not None:
            return eng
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
        Lc = self.col_local.shape[0]
        K = min(int(st.parts_per_link), P)
        n_cl = min(int(st.clusters_checked), self.cl_mem.shape[1]) if st.cluster_size > 0 else 0
        cl_mem, cl_mask = jnp.asarray(self.cl_mem), jnp.asarray(self.cl_mask)
        cl_local = jnp.asarray(self.col_local[np.arange(Lc)[:, None, None], self.cl_mem])
        cl_center, cl_radius = jnp.asarray(self.cl_center), jnp.asarray(self.cl_radius)
        cap_link = jnp.asarray(m.cap_link)
        cap_p0, cap_p1, cap_r = jnp.asarray(m.cap_p0), jnp.asarray(m.cap_p1), jnp.asarray(m.cap_r)
        ci, cj = jnp.asarray(m.self_pairs[:, 0]), jnp.asarray(m.self_pairs[:, 1])
        M_rows = int(st.rows_per_part)
        M_cand = max(M_rows * 3, 12)
        n_pen, n_self = Lc * K * M_rows, len(m.self_pairs)
        n_pen_qp = min(n_pen, int(st.max_pen_rows)) if st.max_pen_rows > 0 else n_pen
        n_self_qp = min(n_self, int(st.max_self_rows)) if st.max_self_rows > 0 else n_self
        n_self_cand = min(n_self, max(n_self_qp + 8, 24))
        n_pen_trim = min(24, n_pen_qp)
        edge_w = 1.0 / math.sqrt(len(CHAIN_EDGES))
        e0, e1 = jnp.asarray(CHAIN_EDGES[:, 0]), jnp.asarray(CHAIN_EDGES[:, 1])
        from extreme_motion_retargeting.tasks.dexterous.solver import segment_params, skew

        fm = self._fast_model()
        ruiz_flag = bool(st.qp_ruiz)
        lix_grid = jnp.arange(Lc)[:, None, None]
        lix_col = jnp.arange(Lc)[:, None]
        eye_nq_b = jnp.eye(nq, dtype=bool)
        iters_far = int(st.iters_far)
        it_clean = int(st.iters_smooth_clean)

        def kin(q):
            R = euler_xyz(q[3:6])
            x = jnp.concatenate([q[:3], rmat_to_quat(R), q[6:]])
            P_l, Jv, Jw, O = fm.kin(x)
            c, s_ = jnp.cos(q[3:6]), jnp.sin(q[3:6])
            ax1 = jnp.array([0.0, c[0], s_[0]])
            ax2 = jnp.array([s_[1], -s_[0] * c[1], c[0] * c[1]])
            E = R.T @ jnp.stack([jnp.array([1.0, 0.0, 0.0]), ax1, ax2], 1)
            B = jnp.zeros((nq, nq)).at[:3, :3].set(jnp.eye(3)).at[3:6, 3:6].set(E).at[6:, 6:].set(jnp.eye(nj))
            JvB, JwB = Jv @ B, Jw @ B

            def jpt(l, p):
                return JvB[l] - skew(p - O[l]) @ JwB[l]

            return P_l, jpt, JvB, JwB, O

        def plane_values(X, pl):
            x, n = X[:, :, :, None, :], pl[:, :, None, :, :]
            return x[..., 0] * n[..., 0] + x[..., 1] * n[..., 1] + x[..., 2] * n[..., 2] + n[..., 3]

        def deepest(V, mask, wd, hc, c_out):
            vfull = jnp.max(V, -1)

            def general(_):
                hfull = jnp.argmax(V, -1)
                w = jnp.take_along_axis(jnp.broadcast_to(wd[:, :, None], V.shape), hfull[..., None], -1)[..., 0]
                hl = jnp.broadcast_to(hc[:, :, None, None], V.shape[:3] + (1,))
                vlink = jnp.take_along_axis(V, hl, -1)[..., 0]
                use = (-vfull > st.exit_plane_depth * w) & c_out[:, :, None] & (st.exit_plane_depth > 0)
                v = jnp.where(use, vlink, vfull)
                h = jnp.where(use, hc[:, :, None], hfull)
                val, j = smallest(jnp.where(mask, v, jnp.inf), M_rows)
                return val, j, jnp.take_along_axis(h, j, -1)

            def no_exit(_):
                val, j = smallest(jnp.where(mask, vfull, jnp.inf), M_rows)
                rows = jnp.take_along_axis(V, j[..., None], 2)
                return val, j, jnp.argmax(rows, -1)

            if not st.exit_plane_depth > 0:
                return no_exit(None)
            may_exit = jnp.any((-vfull > st.exit_plane_depth * jnp.min(wd, -1)[:, :, None]) & c_out[:, :, None])
            return jax.lax.cond(may_exit, general, no_exit, None)

        def eval_samples_with_cid(R_l, t_l, pl, wd, hc, c_out, cid):
            if n_cl > 0:
                cand = cl_mem[lix_grid, cid].reshape(Lc, K, -1)
                cmask = cl_mask[lix_grid, cid].reshape(Lc, K, -1)
                pts_l = cl_local[lix_grid, cid].reshape(Lc, K, -1, 3)
            else:
                cand = jnp.broadcast_to(jnp.arange(col_local.shape[1], dtype=jnp.int32)[None, None],
                                        (Lc, K, col_local.shape[1]))
                cmask = jnp.broadcast_to(col_mask[:, None], (Lc, K, col_local.shape[1]))
                pts_l = jnp.broadcast_to(col_local[:, None], (Lc, K, col_local.shape[1], 3))
            Xs = (R_l[:, None, None, :, 0] * pts_l[..., 0:1] + R_l[:, None, None, :, 1] * pts_l[..., 1:2]
                  + R_l[:, None, None, :, 2] * pts_l[..., 2:3] + t_l[:, None, None, :])
            V = plane_values(Xs, pl)
            mc = min(M_cand, pts_l.shape[2])
            if mc < pts_l.shape[2]:
                v_ub = jnp.where(cmask, jnp.max(V, -1), jnp.inf)
                _, top_c = smallest(v_ub, mc)
                cand_sub = jnp.take_along_axis(cand, top_c, -1).astype(jnp.int32)
            else:
                cand_sub = cand.astype(jnp.int32)
            val, j, h_idx = deepest(V, cmask, wd, hc, c_out)
            s_idx = jnp.take_along_axis(cand, j, -1)
            nrm = jnp.take_along_axis(pl[:, :, None, :, :3], h_idx[..., None, None], 3)[..., 0, :]
            return s_idx, val, nrm, cand_sub

        n_cand_sub = min(M_cand, n_cl * self.cl_mem.shape[2] if n_cl > 0 else self.col_local.shape[1])
        cand_zero = jnp.zeros((Lc, K, n_cand_sub), jnp.int32)

        def select_obj_full(Pq, fr):
            planes = fr["planes"]
            T_l = Pq[col_link]
            R_l, t_l = T_l[:, :3, :3], T_l[:, :3, 3]
            cw = (R_l[:, :, 0] * col_center[:, 0:1] + R_l[:, :, 1] * col_center[:, 1:2]
                  + R_l[:, :, 2] * col_center[:, 2:3] + t_l)
            raw_vb = (cw @ planes[..., :3].reshape(P * H, 3).T).reshape(Lc, P, H) + planes[..., 3][None]
            vb = jnp.max(raw_vb, -1) - col_radius[:, None]
            vb = jnp.where(fr["part_ok"][None] > 0, vb, jnp.inf)
            vb_k, pid = smallest(vb, K)
            near = jnp.any(vb_k < st.pen_query)
            pl = planes[pid]
            vc = raw_vb[lix_col, pid]
            hc, c_out = jnp.argmax(vc, -1), jnp.max(vc, -1) > 0
            wd = fr["widths"][pid]

            def samples(_):
                if n_cl > 0:
                    Xc = (R_l[:, None, :, 0] * cl_center[:, :, 0:1] + R_l[:, None, :, 1] * cl_center[:, :, 1:2]
                          + R_l[:, None, :, 2] * cl_center[:, :, 2:3] + t_l[:, None, :])
                    Vc = jnp.max(plane_values(Xc[:, None], pl), -1)
                    Vc = jnp.where(cl_radius[:, None] >= 0, Vc - cl_radius[:, None], jnp.inf)
                    _, cid = smallest(Vc, n_cl)
                else:
                    cid = None
                return eval_samples_with_cid(R_l, t_l, pl, wd, hc, c_out, cid)

            def no_samples(_):
                return (jnp.zeros((Lc, K, M_rows), jnp.int64), jnp.zeros((Lc, K, M_rows)),
                        jnp.zeros((Lc, K, M_rows, 3)), cand_zero)

            s_idx, val, nrm, cand_sub = jax.lax.cond(near, samples, no_samples, None)
            ok = (vb_k < st.pen_query)[..., None] & (val < st.pen_query)
            return dict(s_idx=s_idx, val=val, nrm=nrm, ok=ok, near=near, pid=pid.astype(jnp.int32), cid=cand_sub)

        def select_obj_cached(Pq, fr, pid, cand_sub):
            planes = fr["planes"]
            T_l = Pq[col_link]
            R_l, t_l = T_l[:, :3, :3], T_l[:, :3, 3]
            pl = planes[pid]
            cw = (R_l[:, :, 0] * col_center[:, 0:1] + R_l[:, :, 1] * col_center[:, 1:2]
                  + R_l[:, :, 2] * col_center[:, 2:3] + t_l)
            vc = (cw[:, None, None, :] * pl[..., :3]).sum(-1) + pl[..., 3]
            hc, max_vc = jnp.argmax(vc, -1), jnp.max(vc, -1)
            c_out = max_vc > 0
            p_ok = jnp.take_along_axis(jnp.broadcast_to(fr["part_ok"][None], (Lc, P)), pid, -1) > 0
            vb_k = jnp.where(p_ok, max_vc - col_radius[:, None], jnp.inf)
            near = jnp.any(vb_k < st.pen_query)
            wd = fr["widths"][pid]

            def samples(_):
                pts_l = col_local[lix_grid, cand_sub]
                cmask = col_mask[lix_grid, cand_sub]
                Xs = (R_l[:, None, None, :, 0] * pts_l[..., 0:1] + R_l[:, None, None, :, 1] * pts_l[..., 1:2]
                      + R_l[:, None, None, :, 2] * pts_l[..., 2:3] + t_l[:, None, None, :])
                V = plane_values(Xs, pl)
                val, j, h_idx = deepest(V, cmask, wd, hc, c_out)
                s_idx = jnp.take_along_axis(cand_sub.astype(jnp.int64), j, -1)
                nrm = jnp.take_along_axis(pl[:, :, None, :, :3], h_idx[..., None, None], 3)[..., 0, :]
                return s_idx, val, nrm

            def no_samples(_):
                return jnp.zeros((Lc, K, M_rows), jnp.int64), jnp.zeros((Lc, K, M_rows)), jnp.zeros((Lc, K, M_rows, 3))

            s_idx, val, nrm = jax.lax.cond(near, samples, no_samples, None)
            ok = (vb_k < st.pen_query)[..., None] & (val < st.pen_query)
            return dict(s_idx=s_idx, val=val, nrm=nrm, ok=ok, near=near, pid=pid, cid=cand_sub)

        def keypoints(Pq, jpt):
            kp = Pq[kp_link][:, :3, 3]
            Jkp = jpt(kp_link, kp)
            R0 = Pq[0][:3, :3]
            e = (kp[e1] - kp[e0]) @ R0
            dJ = Jkp[e1] - Jkp[e0]
            Je = (R0[0, :, None] * dJ[:, 0:1, :] + R0[1, :, None] * dJ[:, 1:2, :]
                  + R0[2, :, None] * dJ[:, 2:3, :]).at[:, :, :6].set(0.0)
            n = jnp.sqrt(jnp.sum(e * e, -1) + 1e-24)
            d = e / n[:, None]
            d_Je = jnp.sum(d[:, :, None] * Je, axis=1)
            Jd = (Je - d[:, :, None] * d_Je[:, None, :]) / n[:, None, None]
            return kp, d, Jkp, Jd

        def wrist_rows_fn(q, fr):
            def u(e):
                return euler_xyz(e).T @ fr["wrist_g"]

            val = fr["wrist_n"] @ u(q[3:6]) - fr["wrist_b"]
            act = (val > -st.wrist_band) & (fr["wrist_on"] > 0)
            Gw = jnp.zeros((4, nq)).at[:, 3:6].set(fr["wrist_n"] @ jax.jacfwd(u)(q[3:6]))
            return {"Gw": jnp.where(act[:, None], Gw, 0.0), "hw": jnp.where(act, -val - st.wrist_margin, 1.0),
                    "wrist_any": jnp.any(act)}

        def build(q, q_prev, fr, w_bone, w_lap, w_self, use_cache, cache):
            Pq, jpt, JvB, JwB, O = kin(q)
            pid_c, cid_c, sc_c = cache
            sel = jax.lax.cond(
                use_cache,
                lambda _: select_obj_cached(Pq, fr, pid_c, cid_c),
                lambda _: select_obj_full(Pq, fr), None)
            kp, d, Jkp, Jd = keypoints(Pq, jpt)
            rb = edge_w * (d - fr["d_src"]).reshape(-1)
            Jb = edge_w * Jd.reshape(-1, nq)
            Jk = jnp.moveaxis(Jkp, 1, 0)
            AtA_Jk = fr["AtA"][None] @ Jk
            Hl = Jk[0].T @ AtA_Jk[0] + Jk[1].T @ AtA_Jk[1] + Jk[2].T @ AtA_Jk[2]
            res_l = fr["AtA"] @ kp + fr["AtC"]
            cl = Jk[0].T @ res_l[:, 0] + Jk[1].T @ res_l[:, 1] + Jk[2].T @ res_l[:, 2]
            ws = fr["w_smooth"]
            Hm = w_bone * Jb.T @ Jb + w_lap * Hl + jnp.diag(ws + wrist_w + 1e-12)
            c = w_bone * Jb.T @ rb + w_lap * cl + ws * (q - q_prev) + wrist_w * q
            okp = sel["ok"].reshape(n_pen)
            hp = jnp.where(okp, (sel["val"] + st.pen_tolerance).reshape(n_pen), 1.0)
            if n_pen_qp < n_pen:
                _, rows = jax.lax.top_k(-hp, n_pen_qp)
                hp, okp = hp[rows], okp[rows]
            else:
                rows = jnp.arange(n_pen)

            def pen_rows(_):
                lr = rows // (K * M_rows)
                ll = col_link[lr]
                T_r = Pq[ll]
                pts_r = col_local[lr, sel["s_idx"].reshape(n_pen)[rows]]
                X = (T_r[:, :3, 0] * pts_r[:, 0:1] + T_r[:, :3, 1] * pts_r[:, 1:2]
                     + T_r[:, :3, 2] * pts_r[:, 2:3] + T_r[:, :3, 3])
                n_r = sel["nrm"].reshape(n_pen, 3)[rows]
                cn_r = jnp.cross(X - O[ll], n_r)
                Gp = -(jnp.sum(n_r[:, :, None] * JvB[ll], axis=1) + jnp.sum(cn_r[:, :, None] * JwB[ll], axis=1))
                return jnp.where(okp[:, None], Gp, 0.0)

            Gp = jax.lax.cond(sel["near"], pen_rows, lambda _: jnp.zeros((len(rows), nq)), None)

            def eval_self_pairs(idx_s):
                Tc = Pq[cap_link]
                Rc, tc = Tc[:, :3, :3], Tc[:, :3, 3]
                p0 = Rc[:, :, 0] * cap_p0[:, 0:1] + Rc[:, :, 1] * cap_p0[:, 1:2] + Rc[:, :, 2] * cap_p0[:, 2:3] + tc
                p1 = Rc[:, :, 0] * cap_p1[:, 0:1] + Rc[:, :, 1] * cap_p1[:, 1:2] + Rc[:, :, 2] * cap_p1[:, 2:3] + tc
                ci_s, cj_s = ci[idx_s], cj[idx_s]
                sa, tb = segment_params(p0[ci_s], p1[ci_s], p0[cj_s], p1[cj_s])
                pa = p0[ci_s] + sa[:, None] * (p1[ci_s] - p0[ci_s])
                pb = p0[cj_s] + tb[:, None] * (p1[cj_s] - p0[cj_s])
                diff = pa - pb
                dist = jnp.sqrt(jnp.sum(diff * diff, -1) + 1e-24)
                phi = dist - cap_r[ci_s] - cap_r[cj_s] - 2.0 * st.self_margin
                return phi, diff, dist, pa, pb, cap_link[ci_s], cap_link[cj_s]

            def eval_self(_):
                def full_self(_):
                    phi, diff, dist, pa, pb, la_a, lb_a = eval_self_pairs(jnp.arange(n_self, dtype=jnp.int32))
                    if n_self_cand < n_self:
                        _, sc_new = jax.lax.top_k(-phi, n_self_cand)
                        sc_new = sc_new.astype(jnp.int32)
                        phi, diff, dist, pa, pb, la_a, lb_a = (
                            phi[sc_new], diff[sc_new], dist[sc_new], pa[sc_new], pb[sc_new], la_a[sc_new], lb_a[sc_new])
                    else:
                        sc_new = jnp.arange(n_self_cand, dtype=jnp.int32)
                    return phi, diff, dist, pa, pb, la_a, lb_a, sc_new

                def cached_self(_):
                    phi, diff, dist, pa, pb, la_a, lb_a = eval_self_pairs(sc_c)
                    return phi, diff, dist, pa, pb, la_a, lb_a, sc_c

                phi, diff, dist, pa, pb, la_a, lb_a, sc_out = jax.lax.cond(
                    use_cache & (n_self_cand < n_self), cached_self, full_self, None)
                oks = phi < st.self_band
                any_s = jnp.any(oks)
                hs_all = jnp.where(oks, phi + st.self_tolerance, 1.0)
                if n_self_qp < n_self_cand:
                    _, srows = smallest(hs_all, n_self_qp)
                    hs_q, oks_q, diff_q, dist_q, pa_q, pb_q, la, lb_ = (
                        hs_all[srows], oks[srows], diff[srows], dist[srows], pa[srows], pb[srows],
                        la_a[srows], lb_a[srows])
                else:
                    hs_q, oks_q, diff_q, dist_q, pa_q, pb_q, la, lb_ = (
                        hs_all, oks, diff, dist, pa, pb, la_a, lb_a)

                def self_j(_):
                    nh = diff_q / dist_q[:, None]
                    cna = jnp.cross(pa_q - O[la], nh)
                    cnb = jnp.cross(pb_q - O[lb_], nh)
                    Gs_raw = -(jnp.sum(nh[:, :, None] * (JvB[la] - JvB[lb_]), axis=1)
                               + jnp.sum(cna[:, :, None] * JwB[la] - cnb[:, :, None] * JwB[lb_], axis=1))
                    return jnp.where(oks_q[:, None], Gs_raw, 0.0)

                Gs_q = jax.lax.cond(any_s, self_j, lambda _: jnp.zeros((n_self_qp, nq)), None)
                return Gs_q, hs_q, any_s, sc_out

            Gs, hs, any_self, sc_next = jax.lax.cond(
                w_self > 0, eval_self,
                lambda _: (jnp.zeros((n_self_qp, nq)), jnp.ones(n_self_qp), jnp.zeros((), bool), sc_c), None)
            lb = jnp.maximum(-st.step_size, fr["lo"] - q)
            ub = jnp.minimum(st.step_size, fr["hi"] - q)
            new_cache = (sel["pid"], sel["cid"], sc_next)
            sel = {**sel, "any_self": any_self, "okp_trim": ~okp[n_pen_trim] if n_pen_trim < n_pen_qp else jnp.zeros((), bool)}
            if wrist:
                sel = {**sel, **wrist_rows_fn(q, fr)}
            return Hm, c, Gp, Gs, hp, hs, lb, ub, sel, new_cache

        pen = jnp.concatenate([jnp.full(n_pen_qp + n_self_qp, st.row_penalty), jnp.full(2 * nq, 1e3 * st.row_penalty)])
        pen_trim = jnp.concatenate([jnp.full(n_pen_trim, st.row_penalty), jnp.full(2 * nq, 1e3 * st.row_penalty)])
        pen_w = jnp.concatenate([jnp.full(n_pen_qp + n_self_qp + 4, st.row_penalty),
                                 jnp.full(2 * nq, 1e3 * st.row_penalty)])

        def solve_box(H_mat, c_vec, lo_b, hi_b):
            fixed = hi_b - lo_b <= 1e-12
            x0 = jnp.where(fixed, lo_b, 0.0)
            H0 = jnp.where((~fixed)[:, None] & (~fixed)[None, :], H_mat, jnp.where(eye_nq_b, 1.0, 0.0))
            rhs0 = jnp.where(~fixed, -(c_vec + H_mat @ x0), x0)
            x = jnp.clip(jnp.linalg.solve(H0, rhs0), lo_b, hi_b)
            clamped = (x <= lo_b + 1e-12) | (x >= hi_b - 1e-12)

            def refine(_):
                free = ~clamped
                x_fix = jnp.where(clamped, x, 0.0)
                H_red = jnp.where(free[:, None] & free[None, :], H_mat, jnp.where(eye_nq_b, 1.0, 0.0))
                rhs = jnp.where(free, -(c_vec + H_mat @ x_fix), x_fix)
                return jnp.clip(jnp.linalg.solve(H_red, rhs), lo_b, hi_b)

            x = jax.lax.cond(jnp.any(clamped & ~fixed), refine, lambda _: x, None)
            g = H_mat @ x + c_vec
            kkt = jnp.all(
                fixed | jnp.where(x <= lo_b + 1e-9, g >= -st.qp_tol,
                                  jnp.where(x >= hi_b - 1e-9, g <= st.qp_tol, jnp.abs(g) <= st.qp_tol)))
            return x, kkt

        eye_box = jnp.vstack([jnp.eye(nq), -jnp.eye(nq)])

        def qp_step(q, q_prev, fr, w_bone, w_lap, w_self, use_cache, cache):
            Hm, c, Gp, Gs, hp, hs, lb, ub, sel, new_cache = build(
                q, q_prev, fr, w_bone, w_lap, w_self, use_cache, cache)
            G = jnp.concatenate([Gp, Gs])
            h = jnp.concatenate([hp, hs])
            hbox = jnp.concatenate([ub, -lb])
            Ga = jnp.concatenate([G, eye_box])
            ha = jnp.concatenate([h, hbox])

            def with_object(_):
                if n_pen_trim < n_pen_qp:
                    return jax.lax.cond(
                        sel["okp_trim"] & ~sel["any_self"],
                        lambda _: eqp.solve(Hm, c, jnp.concatenate([Gp[:n_pen_trim], eye_box]),
                                            jnp.concatenate([hp[:n_pen_trim], hbox]),
                                            penalty=pen_trim, eps_abs=st.qp_tol, ruiz=ruiz_flag).x,
                        lambda _: eqp.solve(Hm, c, Ga, ha, penalty=pen, eps_abs=st.qp_tol, ruiz=ruiz_flag).x,
                        None)
                return eqp.solve(Hm, c, Ga, ha, penalty=pen, eps_abs=st.qp_tol, ruiz=ruiz_flag).x

            def without_object(_):
                def box_fast(_):
                    dq_b, kkt_b = solve_box(Hm, c, lb, ub)
                    return jax.lax.cond(
                        kkt_b, lambda _: dq_b,
                        lambda _: eqp.solve(Hm, c, Ga[n_pen_qp:], ha[n_pen_qp:], penalty=pen[n_pen_qp:],
                                            eps_abs=st.qp_tol, ruiz=ruiz_flag).x, None)

                return jax.lax.cond(
                    sel["any_self"],
                    lambda _: eqp.solve(Hm, c, Ga[n_pen_qp:], ha[n_pen_qp:], penalty=pen[n_pen_qp:],
                                        eps_abs=st.qp_tol, ruiz=ruiz_flag).x,
                    box_fast, None)

            def plain(_):
                return jax.lax.cond(sel["near"], with_object, without_object, None)

            if not wrist:
                return jnp.clip(plain(None), lb, ub), sel, new_cache

            def with_wrist(_):
                Gx = jnp.concatenate([G, sel["Gw"], eye_box])
                hx = jnp.concatenate([h, sel["hw"], hbox])
                return jax.lax.cond(
                    sel["near"],
                    lambda _: eqp.solve(Hm, c, Gx, hx, penalty=pen_w, eps_abs=st.qp_tol, ruiz=ruiz_flag).x,
                    lambda _: eqp.solve(Hm, c, Gx[n_pen_qp:], hx[n_pen_qp:], penalty=pen_w[n_pen_qp:],
                                        eps_abs=st.qp_tol, ruiz=ruiz_flag).x, None)

            return jnp.clip(jax.lax.cond(sel["wrist_any"], with_wrist, plain, None), lb, ub), sel, new_cache

        cache_zero = (jnp.zeros((Lc, K), jnp.int32), cand_zero, jnp.arange(n_self_cand, dtype=jnp.int32))

        def loop(q0, q_prev, fr, max_it, w_bone, w_lap, w_self, first):
            def cond(c):
                return (c[1] < max_it) & ~c[2]

            def body(c):
                q, i, _, _, cache = c
                dq, sel, new_cache = qp_step(q, q_prev, fr, w_bone, w_lap, w_self, (i > 0) & ~first, cache)
                qn = jnp.clip(q + dq, fr["lo"], fr["hi"])
                pen_v = -jnp.min(jnp.where(sel["ok"], sel["val"], jnp.inf))
                return qn, i + 1, jnp.linalg.norm(qn - q) < st.convergence, pen_v, new_cache

            z = jnp.zeros(())
            q, n, _, pen_v, _ = jax.lax.while_loop(
                cond, body, (q0, jnp.zeros((), jnp.int32), jnp.zeros((), bool), z, cache_zero))
            return q, n, pen_v

        def frame_near(Pq, fr):
            T_l = Pq[col_link]
            R_l, t_l = T_l[:, :3, :3], T_l[:, :3, 3]
            cw = (R_l[:, :, 0] * col_center[:, 0:1] + R_l[:, :, 1] * col_center[:, 1:2]
                  + R_l[:, :, 2] * col_center[:, 2:3] + t_l)
            planes = fr["planes"]
            raw_vb = (cw @ planes[..., :3].reshape(P * H, 3).T).reshape(Lc, P, H) + planes[..., 3][None]
            vb = jnp.max(raw_vb, -1) - col_radius[:, None]
            vb = jnp.where(fr["part_ok"][None] > 0, vb, jnp.inf)
            return jnp.any(vb < st.pen_query + 0.010)

        def step(carry, fr):
            q_prev, prev_pen = carry
            first = fr["first"] > 0
            q1, n1, _ = loop(q_prev, q_prev, fr, fr["s1_iters"], st.warmup_weight, 0.0, 0.0, first)
            s2_iters = fr["s2_iters"]
            if it_clean > 0:
                s2_iters = jnp.where(
                    fr["is_clean_step"] & (prev_pen <= st.pen_tolerance + 3e-4),
                    jnp.minimum(s2_iters, jnp.int32(it_clean)),
                    s2_iters)
            if iters_far > 0:
                is_near = jax.lax.cond(
                    first, lambda _: jnp.ones((), bool),
                    lambda _: frame_near(m.poses(jnp.concatenate([q1[:3], rmat_to_quat(euler_xyz(q1[3:6])), q1[6:]])), fr),
                    None)
                s2_iters = jnp.where(first, s2_iters, jnp.where(is_near, s2_iters, jnp.int32(iters_far)))
            q2, n2, pen_v = loop(q1, q_prev, fr, s2_iters, st.pose_prior_weight, st.laplacian_weight, 1.0, first)
            pen_clean = jnp.where(jnp.isfinite(pen_v), jnp.maximum(pen_v, 0.0), 0.0)
            return (q2, pen_clean), (q2, n1, n2, 1e3 * pen_v)

        q_home0 = jnp.clip(jnp.zeros(nq), lo, hi)
        rec0 = (jnp.zeros(nq), jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32), jnp.zeros(()))

        @jax.jit
        def chunk_frames(carry, frs, mask):
            def f(c, inp):
                fr, mk = inp
                use_w = fr["warm"] > 0
                c_ref = (jnp.where(use_w, fr["q_warm"], c[0]), jnp.where(use_w, jnp.inf, c[1]))
                return jax.lax.cond(mk, lambda _: step(c_ref, fr), lambda _: (c, rec0), None)

            return jax.lax.scan(f, carry, (frs, mask))

        eng = {"chunk": chunk_frames, "q_home": (q_home0, jnp.inf), "nq": nq,
               "lo": np.asarray(lo), "hi": np.asarray(hi)}
        self._compiled[key] = eng
        return eng

    def _depth_engine(self, P: int, H: int):
        key = ("depth", P, H)
        eng = self._compiled.lookup(key)
        if eng is not None:
            return eng
        self._compiled.make_room()
        st = self.settings
        m = self.model
        col_link = jnp.asarray(self.col_link)
        col_local = jnp.asarray(self.col_local)
        col_mask = jnp.asarray(self.col_mask)
        col_center, col_radius = jnp.asarray(self.col_center), jnp.asarray(self.col_radius)
        Lc = self.col_local.shape[0]
        K = min(int(st.parts_per_link), P)
        n_cl = min(int(st.clusters_checked), self.cl_mem.shape[1]) if st.cluster_size > 0 else 0
        cl_mask = jnp.asarray(self.cl_mask)
        cl_local = jnp.asarray(self.col_local[np.arange(Lc)[:, None, None], self.cl_mem])
        cl_center, cl_radius = jnp.asarray(self.cl_center), jnp.asarray(self.cl_radius)
        M_rows = int(st.rows_per_part)
        lix_grid = jnp.arange(Lc)[:, None, None]
        lix_col = jnp.arange(Lc)[:, None]

        def plane_values(X, pl):
            x, n = X[:, :, :, None, :], pl[:, :, None, :, :]
            return x[..., 0] * n[..., 0] + x[..., 1] * n[..., 1] + x[..., 2] * n[..., 2] + n[..., 3]

        def deepest_val(V, mask, wd, hc, c_out):
            vfull = jnp.max(V, -1)

            def general(_):
                hfull = jnp.argmax(V, -1)
                w = jnp.take_along_axis(jnp.broadcast_to(wd[:, :, None], V.shape), hfull[..., None], -1)[..., 0]
                hl = jnp.broadcast_to(hc[:, :, None, None], V.shape[:3] + (1,))
                vlink = jnp.take_along_axis(V, hl, -1)[..., 0]
                use = (-vfull > st.exit_plane_depth * w) & c_out[:, :, None] & (st.exit_plane_depth > 0)
                return smallest(jnp.where(mask, jnp.where(use, vlink, vfull), jnp.inf), M_rows)[0]

            def no_exit(_):
                return smallest(jnp.where(mask, vfull, jnp.inf), M_rows)[0]

            if not st.exit_plane_depth > 0:
                return no_exit(None)
            may_exit = jnp.any((-vfull > st.exit_plane_depth * jnp.min(wd, -1)[:, :, None]) & c_out[:, :, None])
            return jax.lax.cond(may_exit, general, no_exit, None)

        @jax.jit
        def depth(qs, frs, mask):
            def f(_, inp):
                q, fr, mk = inp

                def one(_):
                    Pq = m.poses(jnp.concatenate([q[:3], rmat_to_quat(euler_xyz(q[3:6])), q[6:]]))
                    planes = fr["planes"]
                    T_l = Pq[col_link]
                    R_l, t_l = T_l[:, :3, :3], T_l[:, :3, 3]
                    cw = (R_l[:, :, 0] * col_center[:, 0:1] + R_l[:, :, 1] * col_center[:, 1:2]
                          + R_l[:, :, 2] * col_center[:, 2:3] + t_l)
                    raw_vb = (cw @ planes[..., :3].reshape(P * H, 3).T).reshape(Lc, P, H) + planes[..., 3][None]
                    vb = jnp.where(fr["part_ok"][None] > 0, jnp.max(raw_vb, -1) - col_radius[:, None], jnp.inf)
                    vb_k, pid = smallest(vb, K)
                    near = jnp.any(vb_k < st.pen_query)
                    pl = planes[pid]
                    vc = raw_vb[lix_col, pid]
                    hc, c_out = jnp.argmax(vc, -1), jnp.max(vc, -1) > 0
                    wd = fr["widths"][pid]

                    def samples(_):
                        if n_cl > 0:
                            Xc = (R_l[:, None, :, 0] * cl_center[:, :, 0:1] + R_l[:, None, :, 1] * cl_center[:, :, 1:2]
                                  + R_l[:, None, :, 2] * cl_center[:, :, 2:3] + t_l[:, None, :])
                            Vc = jnp.where(cl_radius[:, None] >= 0,
                                           jnp.max(plane_values(Xc[:, None], pl), -1) - cl_radius[:, None], jnp.inf)
                            _, cid = smallest(Vc, n_cl)
                            cmask = cl_mask[lix_grid, cid].reshape(Lc, K, -1)
                            pts_l = cl_local[lix_grid, cid].reshape(Lc, K, -1, 3)
                            Xs = (R_l[:, None, None, :, 0] * pts_l[..., 0:1]
                                  + R_l[:, None, None, :, 1] * pts_l[..., 1:2]
                                  + R_l[:, None, None, :, 2] * pts_l[..., 2:3] + t_l[:, None, None, :])
                            return deepest_val(plane_values(Xs, pl), cmask, wd, hc, c_out)
                        X = (R_l[:, None, :, 0] * col_local[:, :, 0:1] + R_l[:, None, :, 1] * col_local[:, :, 1:2]
                             + R_l[:, None, :, 2] * col_local[:, :, 2:3] + t_l[:, None, :])
                        V = jnp.swapaxes(
                            X[:, :, None, 0:1] * pl[:, None, :, :, 0] + X[:, :, None, 1:2] * pl[:, None, :, :, 1]
                            + X[:, :, None, 2:3] * pl[:, None, :, :, 2] + pl[:, None, :, :, 3], 1, 2)
                        return deepest_val(V, jnp.broadcast_to(col_mask[:, None], V.shape[:3]), wd, hc, c_out)

                    val = jax.lax.cond(near, samples, lambda _: jnp.zeros((Lc, K, M_rows)), None)
                    ok = (vb_k < st.pen_query)[..., None] & (val < st.pen_query)
                    return -jnp.min(jnp.where(ok, val, jnp.inf))

                return None, jax.lax.cond(mk, one, lambda _: jnp.full((), -jnp.inf), None)

            return jax.lax.scan(f, None, (qs, frs, mask))[1]

        eng = {"depth": depth}
        self._compiled[key] = eng
        return eng

    def solve_frames(self, data: dict, *, lo: np.ndarray | None = None, hi: np.ndarray | None = None,
                     q_warm: np.ndarray | None = None, warm: np.ndarray | None = None, wrist: dict | None = None,
                     q_start: np.ndarray | None = None) -> dict:
        """Solve the frames of :meth:`frame_data` (built with ``frames`` / ``palm_frame``) in their order, each
        one after the entry before it. ``lo`` / ``hi`` ``[F, nq]``: per-frame bounds of ``q_solver`` (default:
        the settings'). ``warm`` ``[F]`` with ``q_warm`` ``[F, nq]``: those frames start from, and are smoothed
        toward, ``q_warm`` instead of the previous entry's solution. ``wrist``: the wrist-range rows,
        ``{"n": [F, 4, 3], "b": [F, 4], "g": [F, 3], "on": [F, 4]}`` (rows ``n . (Rxyz(e)^T g) <= b`` where on).
        ``q_start``: the state before the first entry (default: the home pose). Returns ``q`` ``[F, nq]``, the
        iteration counts ``n1`` / ``n2``, the solver's depth ``pen_mm`` and ``scan_s`` / ``compile_s``."""
        st = self.settings
        fr = dict(data["fr"])
        F = len(fr["first"])
        P, H = fr["planes"].shape[1:3]
        eng = self._frames_engine(P, H, wrist=wrist is not None)
        nq = eng["nq"]
        first_b = fr["first"] > 0
        warm_a = np.zeros(F) if warm is None else np.asarray(warm, np.float64)
        is_sm = np.asarray(fr.get("is_smooth", np.zeros(F, bool)), bool) & (warm_a <= 0)
        is_cl = np.asarray(fr.get("is_clean_step", np.zeros(F, bool)), bool) & (warm_a <= 0)
        fr["s1_iters"] = np.where(first_b, int(st.warmup_iters_first), int(st.warmup_iters)).astype(np.int32)
        s2_base = np.where(first_b, int(st.iters_first), int(st.iters)).astype(np.int32)
        fr["s2_iters"] = np.where(is_sm & (st.iters_smooth > 0), int(st.iters_smooth), s2_base).astype(np.int32)
        fr["is_smooth"] = is_sm
        fr["is_clean_step"] = is_cl
        fr["lo"] = np.broadcast_to(eng["lo"], (F, nq)) if lo is None else np.asarray(lo, np.float64)
        fr["hi"] = np.broadcast_to(eng["hi"], (F, nq)) if hi is None else np.asarray(hi, np.float64)
        fr["warm"] = warm_a
        fr["q_warm"] = np.zeros((F, nq)) if q_warm is None else np.asarray(q_warm, np.float64)
        if wrist is not None:
            fr.update(wrist_n=wrist["n"], wrist_b=wrist["b"], wrist_g=wrist["g"],
                      wrist_on=np.asarray(wrist["on"], np.float64))
        frs, mask, n_chunks = _chunked(fr, F)
        t_c = time.perf_counter()
        if not eng.get("warm"):
            jax.block_until_ready(eng["chunk"](eng["q_home"], {k: v[:CHUNK] for k, v in frs.items()}, mask[:CHUNK]))
            eng["warm"] = True
        compile_s = time.perf_counter() - t_c
        t0 = time.perf_counter()
        carry = eng["q_home"] if q_start is None else (jnp.asarray(q_start, jnp.float64), jnp.inf)
        outs = []
        for c in range(n_chunks):
            s = slice(c * CHUNK, (c + 1) * CHUNK)
            carry, rec = eng["chunk"](carry, {k: v[s] for k, v in frs.items()}, mask[s])
            outs.append(rec)
        outs = jax.block_until_ready(outs)
        scan_s = time.perf_counter() - t0
        qs, n1, n2, pen_mm = (np.concatenate([np.asarray(o[i]) for o in outs])[:F] for i in range(4))
        return {"q": qs, "n1": n1, "n2": n2, "pen_mm": pen_mm, "scan_s": scan_s, "compile_s": compile_s}

    def frame_depths(self, planes: dict, qs: np.ndarray, n_obj: int = 0, wrist: bool = False) -> tuple[np.ndarray, float]:
        """``[F]`` deepest penetration (m; negative: clear by that much, -inf: no link within ``pen_query``) of
        the hand at ``q_solver`` ``qs [F, nq]`` into the parts ``planes`` (:meth:`part_planes` of the same frames),
        as the solve's rows measure it, and the compile seconds (0 once compiled)."""
        F = len(qs)
        P, H = planes["planes"].shape[1:3]
        eng = self._depth_engine(P, H)
        frs, mask, n_chunks = _chunked({**planes, "q": np.asarray(qs, np.float64)}, F)
        qp = frs.pop("q")
        t_c = time.perf_counter()
        if not eng.get("depth_warm"):
            jax.block_until_ready(eng["depth"](qp[:CHUNK], {k: v[:CHUNK] for k, v in frs.items()}, mask[:CHUNK]))
            eng["depth_warm"] = True
        compile_s = time.perf_counter() - t_c
        outs = [eng["depth"](qp[c * CHUNK:(c + 1) * CHUNK], {k: v[c * CHUNK:(c + 1) * CHUNK] for k, v in frs.items()},
                             mask[c * CHUNK:(c + 1) * CHUNK]) for c in range(n_chunks)]
        return np.concatenate([np.asarray(o) for o in jax.block_until_ready(outs)])[:F], compile_s

    def release(self) -> None:
        """Drop the compiled engines (rebuilt, and warmed up again, on the next clip)."""
        import gc

        self._compiled.clear()
        for v in self._variants.values():
            v._compiled.clear()
        self._variants.clear()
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
                 fps: float = 30.0, verbose: bool = False,
                 settings: InteractionMeshSettings | None = None, *,
                 contact_mask: np.ndarray | None = None, hand: Any = None,
                 force_idle: bool = False, thumb_map_path: str | None = None) -> InteractionMeshResult:
        st = self.settings if settings is None else settings
        T_full = len(keypoints)
        t_all = time.perf_counter()
        data = self.frame_data(
            keypoints, object_mesh, object_poses, parts, fps, settings=st,
            contact_mask=contact_mask, force_idle=force_idle,
        )
        if data.get("idle", False):
            geom_key = (st.collision_geometry, int(st.samples_per_link), int(st.cluster_size))
            own_geom = (self.settings.collision_geometry, int(self.settings.samples_per_link), int(self.settings.cluster_size))
            eng_owner = self._variants.get(geom_key) if geom_key != own_geom else self
            skey = self._engine_settings_key(st)
            warm_ph = None
            if eng_owner is not None:
                for ck, cv in eng_owner._compiled.items():
                    if isinstance(ck, tuple) and len(ck) == 4 and ck[0] == "im" and ck[1] == skey and cv.get("warm"):
                        warm_ph = (ck[2], ck[3], cv)
                        break
            if warm_ph is not None and T_full >= 4:
                P_w, H_w, eng_w = warm_ph
                L = np.asarray(keypoints, np.float64)
                R_in_full = palm_frame(L) @ (OPERATOR2MANO_RIGHT @ self.align)
                o_in_full = self.root_origins(L, R_in_full)
                lm_i = np.einsum("tnj,tjk->tnk", L - o_in_full[:, None], R_in_full)
                e_i = lm_i[:, CHAIN_EDGES[:, 1]] - lm_i[:, CHAIN_EDGES[:, 0]]
                d_src_i = e_i / np.maximum(np.linalg.norm(e_i, axis=-1, keepdims=True), 1e-12)
                prep_s = time.perf_counter() - t_all
                t_top0 = time.perf_counter()
                L_kp = np.zeros((T_full, N_KP, N_KP))
                kfs_i = list(range(0, T_full, 4))
                for t_s, t_e in zip(kfs_i, kfs_i[1:] + [T_full], strict=True):
                    indptr, j = delaunay_neighbors(lm_i[t_s])
                    deg = np.diff(indptr)
                    i_edge = np.repeat(np.arange(N_KP), deg)
                    sub = lm_i[t_s:t_e]
                    d_sub = sub[:, j] - sub[:, i_edge]
                    w_sub = np.exp(-st.exp_decay_k * np.sqrt(np.sum(d_sub * d_sub, axis=-1)))
                    has = deg > 0
                    if has.all():
                        row_sub = np.add.reduceat(w_sub, indptr[:-1], axis=1)
                    else:
                        row_sub = np.zeros((t_e - t_s, N_KP))
                        nz_r = np.flatnonzero(has)
                        if len(nz_r):
                            row_sub[:, nz_r] = np.add.reduceat(w_sub, indptr[:-1][nz_r], axis=1)
                    L_kp[t_s:t_e, i_edge, j] = -w_sub / np.where(row_sub[:, i_edge] > 1e-6, row_sub[:, i_edge], 1.0)
                    has_idx = np.flatnonzero(has)
                    L_kp[t_s:t_e, has_idx, has_idx] = 1.0
                AtA_i = np.swapaxes(L_kp, 1, 2) @ L_kp
                AtC_i = -(AtA_i @ lm_i)
                topo_s = time.perf_counter() - t_top0
                t_sc0 = time.perf_counter()
                planes_i = np.zeros((T_full, P_w, H_w, 4))
                planes_i[..., 3] = -1e3
                f0_mask = np.arange(T_full) == 0
                first_i = np.ones(T_full, dtype=np.float64)
                s1_i = np.where(f0_mask, int(st.warmup_iters_first), int(st.warmup_iters)).astype(np.int32)
                s2_i = np.where(f0_mask, 6, 1).astype(np.int32)
                fr_i = {
                    "AtA": AtA_i, "AtC": AtC_i, "d_src": d_src_i, "planes": planes_i,
                    "part_ok": np.zeros((T_full, P_w)), "widths": np.full((T_full, P_w, H_w), np.inf),
                    "first": first_i,
                    "w_smooth": np.full(T_full, st.smooth_weight * (st.reference_fps / float(fps)) ** 2),
                    "s1_iters": s1_i, "s2_iters": s2_i, "is_smooth": np.zeros(T_full, dtype=bool),
                }
                n_ch_i = int(math.ceil(T_full / CHUNK))
                pad_i = n_ch_i * CHUNK - T_full
                frs_i = {k: (np.concatenate([v, np.repeat(v[-1:], pad_i, 0)]) if pad_i else v) for k, v in fr_i.items()}
                if pad_i:
                    frs_i["first"][T_full:] = 0.0
                mask_i = np.r_[np.ones(T_full, bool), np.zeros(pad_i, bool)]
                carry_i = eng_w["q_home"]
                outs_i = []
                for c_idx in range(n_ch_i):
                    sl_i = slice(c_idx * CHUNK, (c_idx + 1) * CHUNK)
                    carry_i, rec_i = eng_w["chunk"](carry_i, {k: v[sl_i] for k, v in frs_i.items()}, mask_i[sl_i])
                    outs_i.append(rec_i)
                outs_i = jax.block_until_ready(outs_i)
                qs = np.concatenate([np.asarray(o[0]) for o in outs_i])[:T_full]
                scan_s = time.perf_counter() - t_sc0
                Re = _euler_xyz_to_matrix(qs[:, 3:6])
                Rw = R_in_full @ Re
                tw = o_in_full + np.einsum("tij,tj->ti", R_in_full, qs[:, :3])
                rotvec = _unwrap_rotvec(_matrix_to_rotvec(Rw))
                q_raw = np.concatenate([tw, rotvec, qs[:, 6:]], 1)
                t_f = time.perf_counter()
                win = min(int(st.output_sg_window), T_full if T_full % 2 else T_full - 1)
                q_card = (
                    savgol_filter(q_raw, window_length=win, polyorder=st.output_sg_order, axis=0, mode="interp")
                    if win > st.output_sg_order
                    else q_raw
                )
                q_filtered, q_card = q_card, self._clip_joints(q_card)
                filter_s = time.perf_counter() - t_f
                solve_s = scan_s + topo_s + filter_s
                timing = {
                    "prep_s": prep_s, "topology_s": topo_s, "compile_s": 0.0,
                    "scan_s": scan_s, "filter_s": filter_s, "solve_s": solve_s,
                    "fps": T_full / solve_s if solve_s > 0 else float("inf"),
                    "total_s": time.perf_counter() - t_all,
                }
                diag = {
                    "stage1_iters_mean": 0.0, "stage2_iters_mean": 2.0, "stage2_capped_frac": 0.0,
                    "solver_pen_mm_max": 0.0, "object_parts": 0 if parts is None else int(parts.num_parts),
                    "idle_bypass": True, "delaunay_frames": 0, "solved_frames": int(T_full),
                }
                return InteractionMeshResult(
                    q=q_card, q_solver=qs, palm_rotation=R_in_full, palm_origin=o_in_full,
                    object_points_local=data["obj_local"], timing=timing, diagnostics=diag, q_raw=q_raw,
                    q_filtered=q_filtered,
                )
            prep_s = time.perf_counter() - t_all
            t_f = time.perf_counter()
            q_card, q_raw, qs, R_in, o_in = self.fast_kinematic_free_hand(
                keypoints, hand=hand, sg_window=st.output_sg_window, sg_order=st.output_sg_order,
                thumb_map_path=thumb_map_path,
            )
            kin_s = time.perf_counter() - t_f
            timing = {
                "prep_s": prep_s, "topology_s": 0.0, "compile_s": 0.0,
                "scan_s": 0.0, "filter_s": kin_s, "solve_s": kin_s,
                "fps": T_full / kin_s if kin_s > 0 else float("inf"),
                "total_s": time.perf_counter() - t_all,
            }
            diag = {
                "stage1_iters_mean": 0.0, "stage2_iters_mean": 0.0, "stage2_capped_frac": 0.0,
                "solver_pen_mm_max": 0.0, "object_parts": 0 if parts is None else int(parts.num_parts),
                "idle_bypass": True, "delaunay_frames": 0, "solved_frames": 0,
            }
            return InteractionMeshResult(
                q=q_card, q_solver=qs, palm_rotation=R_in, palm_origin=o_in,
                object_points_local=data["obj_local"], timing=timing, diagnostics=diag, q_raw=q_raw,
            )
        geom_key = (st.collision_geometry, int(st.samples_per_link), int(st.cluster_size))
        own_geom = (self.settings.collision_geometry, int(self.settings.samples_per_link), int(self.settings.cluster_size))
        eng_owner = self
        if geom_key != own_geom:
            if geom_key not in self._variants:
                self._variants[geom_key] = InteractionMeshRetargeter(self.robot, st, self.kmap)
            eng_owner = self._variants[geom_key]
        fr = data["fr"]
        T_s = len(fr["first"])
        P, H = fr["planes"].shape[1:3]
        eng = eng_owner._engine(P, H, st)
        n_chunks = int(math.ceil(T_s / CHUNK))
        pad = n_chunks * CHUNK - T_s

        def padded(a):
            return np.concatenate([a, np.repeat(a[-1:], pad, 0)]) if pad else a

        frs = {k: padded(v) for k, v in fr.items()}
        if pad:
            frs["first"][T_s:] = 0.0
        mask = np.r_[np.ones(T_s, bool), np.zeros(pad, bool)]
        timing = {"prep_s": time.perf_counter() - t_all - data["topology_s"], "topology_s": data["topology_s"]}
        t_c = time.perf_counter()
        if not eng.get("warm"):
            sl = {k: v[:CHUNK] for k, v in frs.items()}
            jax.block_until_ready(eng["chunk"](eng["q_home"], sl, mask[:CHUNK]))
            eng["warm"] = True
        timing["compile_s"] = time.perf_counter() - t_c
        t0 = time.perf_counter()
        carry = eng["q_home"]
        outs = []
        for c in range(n_chunks):
            s = slice(c * CHUNK, (c + 1) * CHUNK)
            carry, rec = eng["chunk"](carry, {k: v[s] for k, v in frs.items()}, mask[s])
            outs.append(rec)
        outs = jax.block_until_ready(outs)
        scan_s = time.perf_counter() - t0
        rec = [np.concatenate([np.asarray(o[i]) for o in outs])[:T_s] for i in range(4)]
        qs_sub, n1, n2, pen_mm = rec
        active_idx = data.get("active_idx")
        t_pchip0 = time.perf_counter()
        if active_idx is not None and len(active_idx) < T_full:
            from scipy.interpolate import PchipInterpolator

            qs = np.empty((T_full, qs_sub.shape[1]), dtype=np.float64)
            qs[active_idx] = qs_sub
            miss_mask = np.ones(T_full, dtype=bool)
            miss_mask[active_idx] = False
            miss_idx = np.flatnonzero(miss_mask)
            if len(miss_idx):
                qs[miss_idx] = PchipInterpolator(active_idx, qs_sub, axis=0)(miss_idx)
        else:
            qs = qs_sub
        pchip_s = time.perf_counter() - t_pchip0
        timing["scan_s"] = scan_s + pchip_s
        Re = _euler_xyz_to_matrix(qs[:, 3:6])
        Rw = data["R_in"] @ Re
        tw = data["o_in"] + np.einsum("tij,tj->ti", data["R_in"], qs[:, :3])
        rotvec = _unwrap_rotvec(_matrix_to_rotvec(Rw))
        q_card = np.concatenate([tw, rotvec, qs[:, 6:]], 1)
        q_raw = q_card
        t_f = time.perf_counter()
        win = min(int(st.output_sg_window), T_full if T_full % 2 else T_full - 1)
        if win > st.output_sg_order:
            q_card = savgol_filter(q_raw, window_length=win, polyorder=st.output_sg_order, axis=0, mode="interp")
        q_filtered, q_card = q_card, self._clip_joints(q_card)
        timing["filter_s"] = time.perf_counter() - t_f
        timing["solve_s"] = timing["scan_s"] + timing["topology_s"] + timing["filter_s"]
        timing["fps"] = T_full / timing["solve_s"] if timing["solve_s"] > 0 else float("inf")
        timing["total_s"] = time.perf_counter() - t_all
        diag = {"stage1_iters_mean": float(n1.mean()), "stage2_iters_mean": float(n2.mean()),
                "stage2_capped_frac": float(np.mean(n2[1:] >= fr["s2_iters"][1:])) if T_s > 1 else 0.0,
                "solver_pen_mm_max": float(np.max(pen_mm)), "object_parts": int(parts.num_parts),
                "idle_bypass": False,
                "delaunay_frames": int(data.get("delaunay_frames", T_s)),
                "solved_frames": int(T_s)}
        if verbose:
            print(f"interaction mesh: {T_full} frames, solve {timing['solve_s']:.2f}s ({timing['fps']:.1f} FPS; "
                  f"topology {timing['topology_s']:.2f}s), compile {timing['compile_s']:.1f}s, "
                  f"iters {diag['stage1_iters_mean']:.1f}+{diag['stage2_iters_mean']:.1f}")
        return InteractionMeshResult(q=q_card, q_solver=qs, palm_rotation=data["R_in"], palm_origin=data["o_in"],
                                     object_points_local=data["obj_local"], timing=timing, diagnostics=diag,
                                     q_raw=q_raw, q_filtered=q_filtered)


def _chunked(fr: dict, F: int) -> tuple[dict, np.ndarray, int]:
    """Per-frame arrays padded (last entry repeated, ``first`` 0) to whole :data:`CHUNK` chunks, the mask of
    the real entries and the chunk count."""
    n_chunks = max(int(math.ceil(F / CHUNK)), 1)
    pad = n_chunks * CHUNK - F
    frs = {k: (np.concatenate([np.asarray(v), np.repeat(np.asarray(v)[-1:], pad, 0)]) if pad else np.asarray(v))
           for k, v in fr.items()}
    if pad and "first" in frs:
        frs["first"][F:] = 0.0
    return frs, np.r_[np.ones(F, bool), np.zeros(pad, bool)], n_chunks


def self_gaps_mm(robot: Any, q: np.ndarray) -> np.ndarray:
    """``[T]`` smallest cross-finger capsule gap (mm) of a CARD-layout trajectory."""
    model = M.HandModel.from_robot(robot)
    f = jax.jit(jax.vmap(lambda qq: jnp.min(model.self_gaps_mm(model.poses_card(qq)))))
    return np.asarray(f(jnp.asarray(q)))


__all__ = ["InteractionMeshResult", "InteractionMeshRetargeter", "KEYPOINT_MAPS", "KeypointMap",
           "laplacian_topology", "palm_frame", "palm_frames", "sample_object_points", "self_gaps_mm",
           "strided_topology", "unwrap_rotvec"]
