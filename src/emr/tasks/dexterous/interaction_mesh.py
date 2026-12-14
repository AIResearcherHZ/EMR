"""Keypoints + object mesh: interaction-mesh retargeting (TopoRetarget's method) on frax and ElastiQP."""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import savgol_filter

from emr.tasks.dexterous import model as model_mod
from emr.tasks.dexterous.config import InteractionMeshSettings

CHUNK, MAX_COMPILED, N_KP = 64, 2, 21
CHAIN_EDGES = np.asarray(
    [
        (c[k], c[k + 1])
        for c in ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
        for k in range(4)
    ]
)
FINGERTIPS = (4, 8, 12, 16, 20)
OPERATOR2MANO_RIGHT = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
unwrap_rotvec = _unwrap_rotvec = model_mod.unwrap_rotvec


@dataclass(frozen=True)
class KeypointMap:
    """Robot side of the 21 keypoints."""

    links: tuple[str, ...]
    palm_links: tuple[str, str]
    collision_excluded: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.links) != N_KP:
            raise ValueError(f"a keypoint map needs {N_KP} links, got {len(self.links)}")


def _build_keypoint_maps() -> dict[str, KeypointMap]:
    f4, fw4 = ("index", "middle", "ring", "pinky"), ("index_finger", "middle_finger", "ring_finger", "pinky")
    return {
        "sharpa_wave": KeypointMap(
            ("right_hand_C_MC", "right_thumb_MC", "right_thumb_MCP_VL", "right_thumb_DP", "right_thumb_fingertip")
            + tuple(s for f in f4 for s in (f"right_{f}_PP", f"right_{f}_MP", f"right_{f}_DP", f"right_{f}_fingertip")),
            ("right_index_MCP_VL", "right_middle_MCP_VL"),
            ("right_thumb_CMC_VL",) + tuple(f"right_{f}_MCP_VL" for f in f4),
        ),
        "unitree_dex5": KeypointMap(
            ("base_link00", "Link_12R", "Link_13R", "Link_14R", "thumb_tip_R")
            + tuple(
                s
                for k, f in zip((2, 3, 4, 5), f4, strict=True)
                for s in (f"Link_{k}2R", f"Link_{k}3R", f"Link_{k}4R", f"{f}_tip_R")
            ),
            ("Link_22R", "Link_32R"),
            ("Link_11R",) + tuple(f"Link_{k}1R" for k in (2, 3, 4, 5)),
        ),
        "wuji_hand2": KeypointMap(
            ("r_mount", "r_thumb_proximal_abd", "r_thumb_middle", "r_thumb_distal", "r_thumb_tip")
            + tuple(s for f in fw4 for s in (f"r_{f}_proximal_abd", f"r_{f}_middle", f"r_{f}_distal", f"r_{f}_tip")),
            ("r_index_finger_proximal", "r_middle_finger_proximal"),
            ("r_thumb_proximal",) + tuple(f"r_{f}_proximal" for f in fw4),
        ),
        "rp_hand": KeypointMap(
            ("base_link", "finger11_link", "finger12_link", "finger13_link", "thumb_tip_R")
            + tuple(
                s
                for k, f in zip((2, 3, 4, 5), f4, strict=True)
                for s in (f"finger{k}1_link", f"finger{k}2_link", f"{f}_dip_R", f"{f}_tip_R")
            ),
            ("finger21_link", "finger31_link"),
        ),
        "linker_hand_l20": KeypointMap(
            ("wrist_site", "thumb_metacarpals", "thumb_proximal", "thumb_distal", "thumb_tip")
            + tuple(s for f in f4 for s in (f"{f}_proximal", f"{f}_middle", f"{f}_distal", f"{f}_tip")),
            ("index_proximal", "middle_proximal"),
            ("thumb_metacarpals_base1", "thumb_metacarpals_base2") + tuple(f"{f}_metacarpals" for f in f4),
        ),
        "linker_hand_o6": KeypointMap(
            ("rh_hand_base_link", "rh_thumb_metacarpals", "rh_thumb_distal", "rh_thumb_ip_site", "rh_thumb_tip")
            + tuple(s for f in f4 for s in (f"rh_{f}_proximal", f"rh_{f}_distal", f"rh_{f}_dip_site", f"rh_{f}_tip")),
            ("rh_index_proximal", "rh_middle_proximal"),
        ),
        "brainco_revo2": KeypointMap(
            (
                "right_base_link",
                "right_thumb_proximal_link",
                "right_thumb_distal_link",
                "right_thumb_ip_site",
                "right_thumb_tip_link",
            )
            + tuple(
                s
                for f in f4
                for s in (
                    f"right_{f}_proximal_link",
                    f"right_{f}_distal_link",
                    f"right_{f}_dip_site",
                    f"right_{f}_tip_link",
                )
            ),
            ("right_index_proximal_link", "right_middle_proximal_link"),
        ),
    }


KEYPOINT_MAPS: dict[str, KeypointMap] = _build_keypoint_maps()


def _palm_frame_svd_single(keypoints: np.ndarray) -> np.ndarray:
    pts = np.asarray(keypoints, np.float64)[[0, 5, 9]]
    xv = pts[0] - pts[2]
    n = np.linalg.svd(pts - pts.mean(0, keepdims=True))[2][2].copy()
    x = xv - np.dot(xv, n) * n
    x /= np.linalg.norm(x)
    z = np.cross(x, n)
    return np.stack([x, -n, -z], 1) if np.dot(z, pts[1] - pts[2]) < 0 else np.stack([x, n, z], 1)


def palm_frame(keypoints: np.ndarray) -> np.ndarray:
    """``[..., 3, 3]`` palm frame (MANO convention) of ``[..., 21, 3]`` keypoints, from keypoints 0 / 5 / 9."""
    kp = np.asarray(keypoints, np.float64)
    a, b = kp[..., 0, :] - kp[..., 9, :], kp[..., 5, :] - kp[..., 9, :]
    na, c = np.sqrt(np.sum(a * a, axis=-1, keepdims=True)), np.cross(b, a)
    nc = np.sqrt(np.sum(c * c, axis=-1, keepdims=True))
    if np.any(degen := (na[..., 0] < 1e-12) | (nc[..., 0] < 1e-12)):
        if kp.ndim == 2:
            return _palm_frame_svd_single(kp)
        out, ok = np.empty(kp.shape[:-2] + (3, 3), np.float64), ~degen
        if np.any(ok):
            xo, no = a[ok] / na[ok], c[ok] / nc[ok]
            out[ok] = np.stack([xo, no, np.cross(xo, no)], axis=-1)
        for idx in np.argwhere(degen):
            out[tuple(idx)] = _palm_frame_svd_single(kp[tuple(idx)])
        return out
    x, n = a / na, c / nc
    return np.stack([x, n, np.cross(x, n)], axis=-1)


_palm_frame = palm_frames = palm_frame


def _euler_xyz_to_matrix(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, np.float64)
    c0, c1, c2 = np.moveaxis(np.cos(e), -1, 0)
    s0, s1, s2 = np.moveaxis(np.sin(e), -1, 0)
    return np.stack(
        [
            np.stack([c1 * c2, -c1 * s2, s1], -1),
            np.stack([s0 * s1 * c2 + c0 * s2, c0 * c2 - s0 * s1 * s2, -s0 * c1], -1),
            np.stack([s0 * s2 - c0 * s1 * c2, c0 * s1 * s2 + s0 * c2, c0 * c1], -1),
        ],
        -2,
    )


def _matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, np.float64)
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = (
        R[..., 0, 0],
        R[..., 0, 1],
        R[..., 0, 2],
        R[..., 1, 0],
        R[..., 1, 1],
        R[..., 1, 2],
        R[..., 2, 0],
        R[..., 2, 1],
        R[..., 2, 2],
    )
    q_abs = np.sqrt(
        np.maximum(
            np.stack((1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22), -1),
            0.0,
        )
    )
    cands = np.stack(
        (
            np.stack((q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01), -1),
            np.stack((m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20), -1),
            np.stack((m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21), -1),
            np.stack((m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2), -1),
        ),
        -2,
    )
    q = np.take_along_axis(cands, np.argmax(q_abs, -1)[..., None, None], -2)[..., 0, :]
    q = np.where(q[..., :1] < 0.0, -q, q) / np.linalg.norm(q, axis=-1, keepdims=True)
    w, v = q[..., 0], q[..., 1:]
    n_sq = np.sum(v * v, -1)
    small = n_sq < 1e-12
    n_safe, w_safe = np.sqrt(np.where(small, 1.0, n_sq)), np.maximum(w, 0.5)
    return (
        v
        * np.where(
            small, (2.0 / w_safe) * (1.0 - n_sq / (3.0 * w_safe * w_safe)), 2.0 * np.arctan2(n_safe, w) / n_safe
        )[..., None]
    )


def euler_xyz(e):
    """Rotation of intrinsic XYZ Euler angles (``Rx @ Ry @ Rz``; MuJoCo's hinge x, y, z chain)."""
    c, s, one, zero = jnp.cos(e), jnp.sin(e), jnp.ones(()), jnp.zeros(())
    return (
        jnp.array([[one, zero, zero], [zero, c[0], -s[0]], [zero, s[0], c[0]]])
        @ jnp.array([[c[1], zero, s[1]], [zero, one, zero], [-s[1], zero, c[1]]])
        @ jnp.array([[c[2], -s[2], zero], [s[2], c[2], zero], [zero, zero, one]])
    )


def rmat_to_quat(R):
    """wxyz quaternion of a rotation matrix (branch-free Shepperd)."""
    t = jnp.trace(R)
    cands = jnp.stack(
        [
            jnp.array([1.0 + t, R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]),
            jnp.array([R[2, 1] - R[1, 2], 1.0 + 2 * R[0, 0] - t, R[0, 1] + R[1, 0], R[0, 2] + R[2, 0]]),
            jnp.array([R[0, 2] - R[2, 0], R[0, 1] + R[1, 0], 1.0 + 2 * R[1, 1] - t, R[1, 2] + R[2, 1]]),
            jnp.array([R[1, 0] - R[0, 1], R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], 1.0 + 2 * R[2, 2] - t]),
        ]
    )
    q = cands[jnp.argmax(jnp.array([t, R[0, 0], R[1, 1], R[2, 2]]))]
    return q / jnp.linalg.norm(q)


def delaunay_neighbors(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The edges of the Delaunay tetrahedralization of ``points`` as CSR ``(indptr, indices)``."""
    from scipy.spatial import Delaunay

    return Delaunay(points).vertex_neighbor_vertices


def _edge_laplacians(
    points: np.ndarray, indptr: np.ndarray, j: np.ndarray, decay_k: float, cols: int, eps: float = 1e-6
) -> np.ndarray:
    F, n, deg = *points.shape[:2], np.diff(indptr)
    i, has = np.repeat(np.arange(n), deg), np.flatnonzero(deg > 0)
    w, row = np.exp(-decay_k * np.linalg.norm(points[:, j] - points[:, i], axis=2)), np.zeros((F, n))
    row[:, has] = np.add.reduceat(w, indptr[has], axis=1)
    keep, L, diag = j < cols, np.zeros((F, n, cols)), has[has < cols]
    L[:, i[keep], j[keep]] = -w[:, keep] / np.where(row[:, i[keep]] > eps, row[:, i[keep]], 1.0)
    L[:, diag, diag] = 1.0
    return L


def keypoint_row_weights(
    lm: np.ndarray, planes: dict, gain: float, sigma: float, n_rows: int, *, normalize: bool = True
) -> np.ndarray:
    """``[F, n_rows]`` square-root weights of the interaction mesh's Laplacian rows: ``sqrt(1 + gain exp(-d / sigma))``
    on the rows of the 21 keypoints, ``d`` the keypoint's distance (m, >= 0) to the nearest convex part of the object
    (the largest plane value: exact on a part's faces, a lower bound elsewhere), and 1 on the object samples' rows.
    Keypoints at the object keep their relation to it more tightly than the rest of the hand keeps its shape. With
    ``normalize`` the squared weights of each frame are rescaled to mean 1: the weight moves between rows, the term's
    total (and so its balance with the smoothness, pose and wrist terms) is unchanged, and frames with no keypoint near
    the object keep weight 1 everywhere.
    """
    pl, ok = planes["planes"], planes["part_ok"] > 0
    F, n_kp, out = len(lm), lm.shape[1], np.ones((len(lm), n_rows))
    for a in range(0, F, 64):
        v = np.einsum("tnk,tphk->tnph", lm[a : a + 64], pl[a : a + 64, ..., :3]) + pl[a : a + 64, None, ..., 3]
        d = np.where(ok[a : a + 64, None], v.max(-1), np.inf).min(-1)
        out[a : a + 64, :n_kp] = 1.0 + gain * np.exp(-np.maximum(d, 0.0) / sigma)
    if normalize:
        out /= out.mean(-1, keepdims=True)
    return np.sqrt(out)


def laplacian_topology(points: np.ndarray, decay_k: float, eps: float = 1e-6, *, return_neighbors: bool = False) -> Any:
    """``[N, N]`` Laplacian of the Delaunay interaction mesh over ``points``: ``L[i, i] = 1``, ``L[i, j] = -w_ij / sum_j
    w_ij`` with ``w_ij = exp(-k |p_i - p_j|)`` over the tetrahedra's edges (TopoRetarget's
    ``calculate_laplacian_matrix``, mode "exp").
    """
    indptr, j = delaunay_neighbors(points)
    L = _edge_laplacians(np.asarray(points, np.float64)[None], indptr, j, decay_k, len(points), eps)[0]
    return (L, (indptr, j)) if return_neighbors else L


def strided_topology(
    points: np.ndarray,
    decay_k: float,
    stride: int,
    frames: np.ndarray | None = None,
    cols: int | None = None,
    span: int = 0,
    disp_tol: float = 0.0,
    return_edges: bool = False,
) -> Any:
    """``[F, N, cols]`` Laplacians (their first ``cols`` columns, default all) of the interaction meshes of ``points [F,
    N, 3]``: Delaunay on every ``stride``-th entry, its edges kept for up to ``stride - 1`` following entries
    (:func:`_edge_laplacians`).
    """
    F, stride, cols = len(points), max(int(stride), 1), (points.shape[1] if cols is None else int(cols))
    out, t, span, tol2, edges, a = (
        np.zeros((F, points.shape[1], cols)),
        (np.arange(F) if frames is None else np.asarray(frames)),
        (int(span) if span > 0 else max(int(stride), 1) - 1),
        float(disp_tol) ** 2,
        [],
        0,
    )
    while a < F:
        b, near_a = a + 1, (np.sum(points[a] * points[a], axis=-1) < 0.15**2 if tol2 > 0.0 else None)
        near_a = None if (near_a is not None and not near_a.any()) else near_a
        while (
            b < F
            and b - a < stride
            and t[b] - t[a] <= span
            and not (
                tol2 > 0.0
                and float(
                    np.max(
                        np.sum(
                            ((points[b, near_a] - points[a, near_a]) if near_a is not None else (points[b] - points[a]))
                            ** 2,
                            axis=-1,
                        )
                    )
                )
                > tol2
            )
        ):
            b += 1
        indptr, j = delaunay_neighbors(points[a])
        edges.append((int(t[a]), indptr, j))
        out[a:b], a = _edge_laplacians(points[a:b], indptr, j, decay_k, cols), b
    return (out, len(edges), edges) if return_edges else (out, len(edges))


def _all_pairs_sq_distance(points: np.ndarray, targets: np.ndarray) -> np.ndarray:
    d2 = np.full(len(points), np.inf)
    for s in range(0, len(targets), 512):
        d2 = np.minimum(d2, np.min(np.sum((points[:, None] - targets[None, s : s + 512]) ** 2, 2), 1))
    return d2


def nearest_sq_distance(points: np.ndarray, targets: np.ndarray, k: int = 2, rel: float = 1e-9) -> np.ndarray:
    """``[N]`` squared distance from each point to its nearest target: the all-pairs minimum ``min_j sum((p_i -
    t_j)**2)`` (:func:`_all_pairs_sq_distance`), the same numbers bit for bit, without visiting all pairs.
    """
    from scipy.spatial import KDTree

    P, Tg = (
        np.asarray(points, np.float64).reshape(-1, 3),
        np.unique(np.asarray(targets, np.float64).reshape(-1, 3), axis=0),
    )
    if len(Tg) <= k:
        return _all_pairs_sq_distance(P, Tg)
    dist, idx = KDTree(Tg).query(P, k=k)
    d2 = np.min(np.sum((P[:, None] - Tg[idx]) ** 2, 2), 1)
    if (unsure := ~(dist[:, -1] > dist[:, 0] * (1.0 + rel))).any():
        d2[unsure] = _all_pairs_sq_distance(P[unsure], Tg)
    return d2


_SAMPLE_MESH_MEMO = None


def _mesh_sample_tables(mesh: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if (md := getattr(mesh, "__dict__", None)) is not None and "_im_sample_tables" in md:
        return md["_im_sample_tables"]
    global _SAMPLE_MESH_MEMO
    from emr.array_cache import array_key
    from emr.prep import Memo

    _SAMPLE_MESH_MEMO = Memo(limit=8) if _SAMPLE_MESH_MEMO is None else _SAMPLE_MESH_MEMO
    verts, faces = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)

    def build():
        adj, ang = (
            np.asarray(mesh.face_adjacency, np.int64).reshape(-1, 2),
            np.abs(np.asarray(mesh.face_adjacency_angles, np.float64)),
        )
        if adj.size and ang.size:
            curv = np.zeros(len(faces))
            np.add.at(curv, adj[:, 0], ang), np.add.at(curv, adj[:, 1], ang)
            curv = np.where(np.isfinite(curv) & (curv > 0.0), curv, 0.0)
            curv = curv / curv.max() if (curv.size and curv.max() > 0) else curv
        else:
            curv = np.ones(len(faces))
        return (
            curv,
            np.asarray(mesh.area_faces, np.float64),
            np.asarray(mesh.triangles_center, np.float64),
            np.asarray(mesh.triangles, np.float64),
        )

    out = _SAMPLE_MESH_MEMO.get(array_key(verts, faces), build)
    if md is not None:
        md["_im_sample_tables"] = out
    return out


def sample_object_points(
    mesh: Any, tips_local: np.ndarray, count: int, seed: int, sigma: float, alpha: float
) -> np.ndarray:
    """``[count, 3]`` object-frame surface points, faces drawn by area x (1 + curvature + alpha x fingertip proximity)
    (TopoRetarget's "proxcurv" sampler).
    """
    curv, areas, centers, triangles = _mesh_sample_tables(mesh)
    prox = np.exp(
        -0.5 * nearest_sq_distance(centers, np.asarray(tips_local, np.float64).reshape(-1, 3)) / (sigma * sigma)
    )
    prox = np.where(np.isfinite(prox) & (prox > 0.0), prox, 0.0)
    prox = prox / prox.max() if (prox.size and prox.max() > 0) else prox
    w = areas * (1.0 + curv + alpha * prox)
    w = areas if (not np.all(np.isfinite(w)) or w.sum() <= 0) else w
    rng = np.random.default_rng(seed)
    fi, uv = rng.choice(len(areas), size=count, replace=True, p=w / w.sum()), rng.random((count, 2))
    su = np.sqrt(uv[:, 0])
    return np.einsum("nf,nfd->nd", np.column_stack((1.0 - su, su * (1.0 - uv[:, 1]), su * uv[:, 1])), triangles[fi])


def _pad_parts_bucket(p_real: int) -> int:
    return next((b for b in (8, 16, 32) if p_real <= b), 1 << int(math.ceil(math.log2(max(p_real, 1)))))


@dataclass
class InteractionMeshResult:
    """``q`` in CARD's layout ``[T, 6 + J]`` (world root translation, axis-angle, joints), after the output filter
    (``InteractionMeshSettings.output_sg_window``) with the joints clipped to their limits; ``q_raw`` before the
    filter; ``q_filtered`` after the filter, before the clip (None when the path does not clip): the start of a frax
    variant on this keypoint prior, which bounds its joints itself.
    """

    q: np.ndarray
    q_solver: np.ndarray
    palm_rotation: np.ndarray
    palm_origin: np.ndarray
    object_points_local: np.ndarray
    timing: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    q_raw: np.ndarray | None = None
    q_filtered: np.ndarray | None = None


class InteractionMeshRetargeter:
    """Keypoints + object mesh retargeting (module docstring) for one robot hand."""

    def __init__(
        self, robot: Any, settings: InteractionMeshSettings | None = None, keypoint_map: KeypointMap | None = None
    ) -> None:
        from emr.solvers.jax_setup import CompiledCache

        self.robot, self.settings = robot, settings or InteractionMeshSettings()
        self.kmap = keypoint_map or KEYPOINT_MAPS[str(getattr(getattr(robot, "config", None), "name", "sharpa_wave"))]
        self.model = m = model_mod.HandModel.from_robot(robot)
        idx = {n: i for i, n in enumerate(m.link_names)}
        self.kp_link = np.asarray([idx[n] for n in self.kmap.links])
        P0, pts = m.rest_poses(), np.zeros((N_KP, 3))
        root = P0[idx[self.kmap.links[0]]]
        for k, n in ((5, self.kmap.palm_links[0]), (9, self.kmap.palm_links[1])):
            pts[k] = (P0[idx[n]][:3, 3] - root[:3, 3]) @ root[:3, :3]
        self.align = OPERATOR2MANO_RIGHT.T @ palm_frame(pts).T
        k0, self.root_kp0 = idx[self.kmap.links[0]], np.zeros(3)
        while k0 != 0:
            src = m.link_src[k0]
            if src is None or src[0] != "fixed" or not np.allclose(src[2][:3, :3], np.eye(3), atol=1e-12):
                raise ValueError("keypoint 0 must map to the robot's root link or a frame fixed to it without rotation")
            self.root_kp0, k0 = self.root_kp0 + np.asarray(src[2][:3, 3], np.float64), src[1]
        st = self.settings
        if st.collision_geometry == "convex_hull":
            from emr.tasks.dexterous.parts_collision import robot_hull_collision

            hc = robot_hull_collision(self.robot, self.kmap.collision_excluded)
            surf, sl = np.asarray(hc["surf_local"]), np.asarray(hc["surf_link"])
        elif st.collision_geometry == "surface":
            surf, sl = np.asarray(m.surf), np.asarray(m.surf_link)
        else:
            raise ValueError(f"collision_geometry must be 'surface' or 'convex_hull', not {st.collision_geometry!r}")
        excl = {idx[n] for n in self.kmap.collision_excluded}
        links, S = [l for l in np.unique(sl) if l not in excl], int(st.samples_per_link)
        mem, mask, counts = np.zeros((len(links), S), np.int64), np.zeros((len(links), S), bool), []
        for r, l in enumerate(links):
            ids = np.flatnonzero(sl == l)
            sub = ids[model_mod.farthest_point_indices(surf[ids], S)]
            mem[r, : len(sub)], mem[r, len(sub) :], mask[r, : len(sub)] = sub, sub[0], True
            counts.append(len(sub))
        self.col_link, self.col_local, self.col_mask = np.asarray(links), surf[mem], mask
        self.col_center = c = np.where(mask[..., None], self.col_local, 0.0).sum(1) / mask.sum(1)[:, None]
        self.col_radius = np.max(np.where(mask, np.linalg.norm(self.col_local - c[:, None], axis=-1), 0.0), 1)
        G = max(int(st.cluster_size), 1)
        per = [
            model_mod.clusters_of(self.col_local[r, : counts[r]], np.zeros(counts[r], int), G, G)
            for r in range(len(links))
        ]
        Cn = max(len(p[0]) for p in per)
        self.cl_mem, self.cl_mask = np.zeros((len(links), Cn, G), np.int64), np.zeros((len(links), Cn, G), bool)
        self.cl_center, self.cl_radius = np.zeros((len(links), Cn, 3)), np.full((len(links), Cn), -1e3)
        for r, (cm, cmk, cc, cr, _) in enumerate(per):
            (
                self.cl_mem[r, : len(cm)],
                self.cl_mask[r, : len(cm)],
                self.cl_center[r, : len(cm)],
                self.cl_radius[r, : len(cm)],
            ) = cm, cmk, cc, cr
        self._self_pairs = m.self_pairs[np.sort(np.unique(m.self_pairs, axis=0, return_index=True)[1])]
        self._compiled: CompiledCache = CompiledCache(MAX_COMPILED)
        self._variants: dict[tuple[Any, ...], InteractionMeshRetargeter] = {}
        self._free_kin_cache: dict[str, Any] = {}

    def _free_kin_helper(self, thumb_map_path: str | None = None) -> Any:
        if (key := "" if thumb_map_path is None else str(thumb_map_path)) in self._free_kin_cache:
            return self._free_kin_cache[key]
        from pathlib import Path

        from emr import params
        from emr.paths import REPO_ROOT, resolve_repo_path
        from emr.tasks.dexterous.config import load_task_config
        from emr.tasks.dexterous.init import GeometricInitializer
        from emr.tasks.dexterous.thumb_map import ThumbAffineMap

        tm = thumb_map_path
        if tm is None:
            try:
                tm = load_task_config(
                    resolve_repo_path(
                        params.task_config_path(
                            "dexterous",
                            "mano",
                            str(getattr(getattr(self.robot, "config", None), "name", "sharpa_wave")),
                        )
                    )
                ).objective.init_thumb_map
            except Exception:
                tm = None
        try:
            gi = GeometricInitializer(
                self.robot,
                **(
                    {"thumb_map": ThumbAffineMap.load(Path(tm) if Path(tm).is_absolute() else REPO_ROOT / tm)}
                    if tm
                    else {}
                ),
            )
        except Exception:
            gi = None
        return self._free_kin_cache.setdefault(key, gi)

    def fast_kinematic_free_hand(
        self,
        keypoints: np.ndarray,
        *,
        hand: Any = None,
        sg_window: int = 7,
        sg_order: int = 3,
        thumb_map_path: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Kinematic hand pose from the keypoints alone (no object): wrist from the palm frame, joints from the
        geometric initializer, Savitzky-Golay filtered (``sg_window``, ``sg_order``). Returns ``(q_card, q_raw,
        q_filtered, R_in, o_in)``.
        """
        from scipy.ndimage import gaussian_filter1d

        from emr.human.hand import fallback_palmar_directions
        from emr.human.regions import distal_region, region_index

        L, T = np.asarray(keypoints, np.float64), len(keypoints)
        (R_in, o_in), lo_j, hi_j = (
            self.keypoint_palm_frames(L),
            np.asarray(self.model.q_lower, np.float64),
            np.asarray(self.model.q_upper, np.float64),
        )
        if (gi := self._free_kin_helper(thumb_map_path)) is not None:
            n_th = (
                hand.pad_normals()[:, 0]
                if hand is not None and hasattr(hand, "pad_normals")
                else fallback_palmar_directions(L, "right")[:, region_index(distal_region("thumb"))]
            )
            theta, _ = gi.angles_from_keypoints(L, n_th, "right")
        else:
            theta = np.broadcast_to(0.5 * (lo_j + hi_j), (T, self.model.n_joints)).copy()
        qs, q_raw = (
            np.concatenate([np.zeros((T, 6), np.float64), theta], 1),
            np.concatenate([o_in, unwrap_rotvec(_matrix_to_rotvec(R_in)), theta], 1),
        )
        q_card = q_raw.copy()
        if sg_window > 1 and T > 3:
            if (win := min(int(sg_window), T if T % 2 else T - 1)) > sg_order:
                q_card[:, :6] = savgol_filter(
                    q_raw[:, :6], window_length=win, polyorder=sg_order, axis=0, mode="interp"
                )
            q_card[:, 6:] = gaussian_filter1d(theta, sigma=3.5, axis=0, mode="nearest")
        q_card[:, 6:] = np.clip(q_card[:, 6:], lo_j, hi_j)
        return q_card, q_raw, qs, R_in, o_in

    def _clip_joints(self, q_card: np.ndarray) -> np.ndarray:
        out = np.array(q_card, dtype=np.float64, copy=True)
        out[:, 6:] = np.clip(
            out[:, 6:], np.asarray(self.model.q_lower, np.float64), np.asarray(self.model.q_upper, np.float64)
        )
        return out

    @staticmethod
    def _near_frames(L: np.ndarray, parts: Any, pen_query: float) -> np.ndarray:
        cen, rad = parts.spheres()
        cand, near = (
            np.flatnonzero(np.sqrt(np.sum((L - cen[:, None, :]) ** 2, axis=-1)).min(1) - rad < pen_query),
            np.zeros(len(L), bool),
        )
        if not len(cand):
            return near
        pc, pr, Lc, Rc, tc = parts.part_centers, parts.part_radii, L[cand], parts.rotations[cand], parts.origins[cand]
        if getattr(parts, "per_part", False):
            cw_p = np.einsum("tpij,pj->tpi", Rc, pc) + tc
            d2 = (
                np.sum(Lc * Lc, -1)[..., None]
                + np.sum(cw_p * cw_p, -1)[:, None, :]
                - 2.0 * (Lc @ np.swapaxes(cw_p, -1, -2))
            )
        else:
            xl = np.einsum("tji,tkj->tki", Rc, Lc - tc[:, None])
            d2 = np.sum(xl * xl, -1)[..., None] + np.sum(pc * pc, -1)[None, None, :] - 2.0 * (xl @ pc.T)
        near[cand] = (np.sqrt(np.maximum(d2.min(1), 0.0)) - pr[None, :]).min(1) < pen_query
        return near

    def root_origins(self, keypoints: np.ndarray, R_in: np.ndarray) -> np.ndarray:
        """``o_in [T, 3]``: the robot root's origin for the frames ``R_in``: the wrist keypoint, less the offset of the
        keypoint-0 frame on the root (zero when keypoint 0 is the root link).
        """
        o_in = np.asarray(keypoints, np.float64)[:, 0].copy()
        return o_in - np.asarray(R_in, np.float64) @ self.root_kp0 if self.root_kp0.any() else o_in

    def keypoint_palm_frames(self, keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(R_in [T, 3, 3], o_in [T, 3])``: the keypoints' palm frames composed with the robot's alignment."""
        L = np.asarray(keypoints, np.float64)
        R_in = _palm_frame(L) @ (OPERATOR2MANO_RIGHT @ self.align)
        return R_in, self.root_origins(L, R_in)

    def object_sample_sets(
        self,
        keypoints: np.ndarray,
        object_mesh: Any,
        object_poses: np.ndarray,
        st: InteractionMeshSettings | None = None,
    ) -> list[tuple]:
        """The object samples of a clip, as :meth:`frame_data` draws them: ``[(local [n, 3], poses [T, 4, 4])]`` per
        rigid body (one entry for a rigid object).
        """
        st, L = (self.settings if st is None else st), np.asarray(keypoints, np.float64)
        T, tips_in = (
            len(L),
            lambda P: np.einsum("tnj,tjk->tnk", L[:, FINGERTIPS] - P[:, None, :3, 3], P[:, :3, :3]).reshape(-1, 3),
        )
        if not isinstance(object_mesh, (list, tuple)):
            P = np.asarray(object_poses, np.float64).reshape(T, 4, 4)
            return [
                (
                    sample_object_points(
                        object_mesh, tips_in(P), st.object_samples, st.sampler_seed, st.sampler_sigma, st.sampler_alpha
                    ),
                    P,
                )
            ]
        bodies = list(object_mesh)
        area = np.array([float(b.mesh.area) for b in bodies])
        share = st.object_samples * area / area.sum()
        counts = np.floor(share).astype(int)
        counts[np.argsort(-(share - counts))[: st.object_samples - counts.sum()]] += 1
        return [
            (
                sample_object_points(
                    b.mesh,
                    tips_in(P := np.asarray(b.poses, np.float64).reshape(T, 4, 4)),
                    int(n),
                    st.sampler_seed,
                    st.sampler_sigma,
                    st.sampler_alpha,
                ),
                P,
            )
            for b, n in zip(bodies, counts, strict=True)
            if n > 0
        ]

    @staticmethod
    def part_planes(parts: Any, R_in: np.ndarray, o_in: np.ndarray, frames: np.ndarray | slice) -> dict:
        """The convex parts' planes, part mask and plane widths of ``frames`` in the frames ``(R_in, o_in)`` (one per
        entry of ``frames``), padded to a power-of-two part count (:meth:`frame_data`'s).
        """
        eq = np.asarray(parts.equations, np.float64)
        P_real, H_eq = eq.shape[:2]
        P_pad, Rp, tp, R_in_T, n = (
            _pad_parts_bucket(P_real),
            parts.rotations[frames],
            parts.origins[frames],
            np.swapaxes(R_in, -1, -2),
            len(R_in),
        )
        if getattr(parts, "per_part", False):
            n_palm, b_off = (
                eq[None, :, :, :3] @ np.swapaxes(R_in_T[:, None] @ Rp, -1, -2),
                (eq[None, :, :, :3] @ np.einsum("tpij,tpi->tpj", Rp, o_in[:, None] - tp)[..., None])[..., 0],
            )
        else:
            eq_T = eq[:, :, :3].reshape(-1, 3).T
            n_palm, b_off = (
                ((R_in_T @ Rp) @ eq_T).swapaxes(1, 2).reshape(n, P_real, H_eq, 3),
                (np.einsum("tij,ti->tj", Rp, o_in - tp) @ eq_T).reshape(n, P_real, H_eq),
            )
        planes, part_ok, widths = np.zeros((n, P_pad, H_eq, 4)), np.zeros((n, P_pad)), np.full((n, P_pad, H_eq), np.inf)
        planes[..., 3] = -1e3
        planes[:, :P_real, :, :3], planes[:, :P_real, :, 3] = (
            n_palm,
            np.where(eq[None, ..., 3] <= -1e3 + 1e-9, -1e3, eq[None, ..., 3] + b_off),
        )
        part_ok[:, :P_real], widths[:, :P_real] = 1.0, parts.plane_widths[None]
        return {"planes": planes, "part_ok": part_ok, "widths": widths}

    @staticmethod
    def _smooth_step(lm: np.ndarray, obj: np.ndarray, has_obj: bool) -> np.ndarray:
        dkp = np.max(np.sqrt(np.sum((lm[1:] - lm[:-1]) ** 2, axis=-1)), axis=1)
        return (
            np.maximum(
                dkp,
                np.sqrt(
                    np.max(
                        np.where(
                            np.sum(obj[1:] ** 2, axis=-1) < 0.25**2, np.sum((obj[1:] - obj[:-1]) ** 2, axis=-1), 0.0
                        ),
                        axis=1,
                    )
                ),
            )
            if has_obj
            else dkp
        )

    def frame_data(
        self,
        keypoints: np.ndarray,
        object_mesh: Any,
        object_poses: np.ndarray,
        parts: Any,
        fps: float = 30.0,
        settings: InteractionMeshSettings | None = None,
        *,
        contact_mask: np.ndarray | None = None,
        force_idle: bool = False,
        palm_frame: tuple[np.ndarray, np.ndarray] | None = None,
        frames: np.ndarray | None = None,
        samples: list[tuple] | None = None,
        reuse_edges: list | None = None,
    ) -> dict:
        """Per-frame inputs of the interaction-mesh solve (object samples, Delaunay edges, contact weights); ``{"idle":
        True, ...}`` without object parts or with ``force_idle``.
        """
        subset_mode = palm_frame is not None or frames is not None or samples is not None or reuse_edges is not None
        st, L = (self.settings if (settings is None or subset_mode) else settings), np.asarray(keypoints, np.float64)
        T = len(L)
        if not subset_mode:
            if force_idle or parts is None:
                return {"idle": True, "topology_s": 0.0, "delaunay_frames": 0, "obj_local": np.zeros((0, 3))}
            need_near = (
                st.idle_bypass
                or st.topo_stride > 1
                or int(st.noncontact_stride) > 1
                or int(st.iters_smooth) > 0
                or int(st.iters_far) > 0
            )
            near_all = (
                self._near_frames(L, parts, float(getattr(st, "idle_query", st.pen_query))) if need_near else None
            )
            if (
                st.idle_bypass
                and not (contact_mask is not None and bool(np.asarray(contact_mask, bool).any()))
                and near_all is not None
                and not near_all.any()
            ):
                return {"idle": True, "topology_s": 0.0, "delaunay_frames": 0, "obj_local": np.zeros((0, 3))}
            R_in_full, o_in_full, active_idx = *self.keypoint_palm_frames(L), None
            if (nc_stride := int(st.noncontact_stride)) > 1 and T >= 6:
                base_c = (
                    np.asarray(contact_mask, bool)
                    if contact_mask is not None
                    else self._near_frames(L, parts, min(0.025, float(st.pen_query)))
                )
                keep = base_c.copy()
                for d in (1, 2, 3):
                    keep[:-d] |= base_c[d:]
                    keep[d:] |= base_c[:-d]
                keep[0] = keep[-1] = True
                active_idx = np.flatnonzero(keep | ((np.arange(T) % nc_stride) == 0))
                active_idx = None if len(active_idx) == T else active_idx
            idx_sl: np.ndarray | slice = slice(None) if active_idx is None else active_idx
            R_in, o_in, near_frame = (
                R_in_full[idx_sl],
                o_in_full[idx_sl],
                (None if near_all is None else near_all[idx_sl]),
            )
        else:
            idx_sl = np.arange(T) if frames is None else np.asarray(frames, np.int64)
            R_all, o_all = (
                self.keypoint_palm_frames(L[idx_sl])
                if palm_frame is None
                else (palm_frame[0][idx_sl], palm_frame[1][idx_sl])
            )
            R_in, o_in = np.asarray(R_all, np.float64), np.asarray(o_all, np.float64)

        L_s = L[idx_sl]
        F, lm = len(L_s), np.einsum("tnj,tjk->tnk", L_s - o_in[:, None], R_in)
        samp = self.object_sample_sets(L, object_mesh, object_poses, st=st) if samples is None else samples
        obj_local = np.concatenate([loc for loc, _ in samp])
        obj = (
            np.concatenate(
                [((loc @ np.swapaxes(P[idx_sl, :3, :3], -1, -2)) + P[idx_sl, None, :3, 3]) for loc, P in samp], 1
            )
            - o_in[:, None]
        ) @ R_in
        pts, t0, edges = np.concatenate([lm, obj], 1), time.perf_counter(), None
        if subset_mode and isinstance(idx_sl, np.ndarray):
            if reuse_edges:
                pos, A = (
                    np.clip(
                        np.searchsorted(np.array([et for et, _, _ in reuse_edges], np.int64), idx_sl, side="right") - 1,
                        0,
                        len(reuse_edges) - 1,
                    ),
                    np.zeros((F, pts.shape[1], N_KP)),
                )
                for g in np.unique(pos):
                    A[pos == g] = _edge_laplacians(
                        pts[pos == g], reuse_edges[int(g)][1], reuse_edges[int(g)][2], st.exp_decay_k, N_KP
                    )
                n_delaunay, edges = 0, reuse_edges
            else:
                A, n_delaunay, edges = strided_topology(
                    pts,
                    st.exp_decay_k,
                    st.topology_stride,
                    idx_sl,
                    cols=N_KP,
                    span=st.topology_span,
                    disp_tol=st.topology_disp_tol,
                    return_edges=True,
                )
        else:
            stride = (
                min(int(st.topo_stride), 2)
                if (is_artic := isinstance(object_mesh, (list, tuple)))
                else int(st.topo_stride)
            )
            if stride <= 1 or F <= 1:
                A, n_delaunay = np.stack([laplacian_topology(pts[t], st.exp_decay_k)[:, :N_KP] for t in range(F)]), F
            else:
                A, kfs, last_kf = np.zeros((F, pts.shape[1], N_KP)), [0], 0
                tol_sq = (min(float(st.topo_disp_tol), 0.004) if is_artic else float(st.topo_disp_tol)) ** 2
                far_tol_sq = max(4.0 * tol_sq, 0.020**2)
                for t in range(1, F):
                    now_n, was_n = (
                        near_frame is None or bool(near_frame[t]),
                        near_frame is None or bool(near_frame[last_kf]),
                    )
                    is_n = now_n or was_n
                    if (
                        (t - last_kf) >= (stride if is_n else 2 * stride)
                        or (now_n and not was_n)
                        or (
                            tol_sq > 0.0
                            and float(np.max(np.sum((pts[t] - pts[last_kf]) ** 2, axis=-1)))
                            > (tol_sq if is_n else far_tol_sq)
                        )
                    ):
                        kfs.append(t)
                        last_kf = t
                for t_s, t_e in zip(kfs, kfs[1:] + [F], strict=True):
                    A[t_s:t_e] = _edge_laplacians(pts[t_s:t_e], *delaunay_neighbors(pts[t_s]), st.exp_decay_k, N_KP)
                n_delaunay = len(kfs)
        fr_planes = self.part_planes(parts, R_in, o_in, idx_sl) if float(st.contact_weight) > 0.0 else None
        if fr_planes is not None:  # opt-in: keypoints at the object keep their relation to it more tightly
            A = A * keypoint_row_weights(lm, fr_planes, st.contact_weight, st.contact_sigma, A.shape[1])[..., None]
        AtA, topo_s = np.swapaxes(A, 1, 2) @ A, time.perf_counter() - t0
        e = lm[:, CHAIN_EDGES[:, 1]] - lm[:, CHAIN_EDGES[:, 0]]
        d_src, first = (
            e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-12),
            (np.arange(F) == 0).astype(np.float64),
        )
        is_smooth, is_clean_step, base_ws = (
            np.zeros(F, bool),
            np.zeros(F, bool),
            st.smooth_weight * (st.reference_fps / float(fps)) ** 2,
        )
        gap = (
            np.diff(idx_sl, prepend=idx_sl[0] - 1).astype(np.float64)
            if subset_mode and isinstance(idx_sl, np.ndarray)
            else np.ones(F)
        )
        if int(st.iters_smooth) > 0 and F > 1:
            dstep = self._smooth_step(lm, obj, len(obj_local) > 0)
            is_smooth[1:] = (gap[1:] == 1.0) & (dstep < float(st.smooth_disp_tol))
            is_clean_step[1:] = ((gap[1:] == 1.0) & (dstep < 0.008)) if subset_mode else is_smooth[1:]
        fr = {
            "AtA": AtA,
            "AtC": -(AtA @ lm),
            "d_src": d_src,
            **(self.part_planes(parts, R_in, o_in, idx_sl) if fr_planes is None else fr_planes),
            "first": first,
            "is_smooth": is_smooth,
            "is_clean_step": is_clean_step,
            "w_smooth": base_ws / (gap**2) if subset_mode else np.full(F, base_ws),
        }
        if subset_mode:
            return {
                "fr": fr,
                "R_in": R_in,
                "o_in": o_in,
                "obj_local": obj_local,
                "topology_s": topo_s,
                "landmarks_palm": lm,
                "object_palm": obj,
                "frames": idx_sl,
                "delaunay_frames": n_delaunay,
                "delaunay_edges": edges,
            }
        s2_iters = np.where(first > 0, int(st.iters_first), int(st.iters)).astype(np.int32)
        if int(st.iters_smooth) > 0 and F > 1:
            s2_iters[1:] = np.where(is_smooth[1:], int(st.iters_smooth), s2_iters[1:])
        fr.update(
            s1_iters=np.where(first > 0, int(st.warmup_iters_first), int(st.warmup_iters)).astype(np.int32),
            s2_iters=s2_iters,
        )
        return {
            "fr": fr,
            "R_in": R_in_full,
            "o_in": o_in_full,
            "active_idx": active_idx,
            "obj_local": obj_local,
            "topology_s": topo_s,
            "landmarks_palm": lm,
            "object_palm": obj,
            "idle": False,
            "delaunay_frames": n_delaunay,
        }

    @staticmethod
    def _engine_settings_key(st: InteractionMeshSettings) -> tuple[Any, ...]:
        return (
            st.laplacian_weight,
            st.smooth_weight,
            st.warmup_weight,
            st.pose_prior_weight,
            st.wrist_t_weight,
            st.wrist_r_weight,
            st.wrist_t_limit,
            st.wrist_r_limit,
            st.step_size,
            st.convergence,
            st.qp_tol,
            st.row_penalty,
            st.pen_tolerance,
            st.pen_query,
            st.parts_per_link,
            st.clusters_checked,
            st.rows_per_part,
            st.max_pen_rows,
            st.max_self_rows,
            st.exit_plane_depth,
            st.self_margin,
            st.self_tolerance,
            st.self_band,
            bool(st.qp_ruiz),
            int(st.iters_far),
            int(st.iters_smooth_clean),
        )

    def _part_collision_ops(self, P: int, H: int, st: InteractionMeshSettings):
        col_link, col_local, col_mask = (
            jnp.asarray(self.col_link),
            jnp.asarray(self.col_local),
            jnp.asarray(self.col_mask),
        )
        col_center, col_radius = jnp.asarray(self.col_center), jnp.asarray(self.col_radius)
        Lc, K, M_rows = self.col_local.shape[0], min(int(st.parts_per_link), P), int(st.rows_per_part)
        n_cl = min(int(st.clusters_checked), self.cl_mem.shape[1]) if st.cluster_size > 0 else 0
        cl_mem, cl_mask = jnp.asarray(self.cl_mem), jnp.asarray(self.cl_mask)
        cl_local, cl_center, cl_radius = (
            jnp.asarray(self.col_local[np.arange(Lc)[:, None, None], self.cl_mem]),
            jnp.asarray(self.cl_center),
            jnp.asarray(self.cl_radius),
        )
        M_cand = max(M_rows * 3, 12)
        lix_grid, lix_col = jnp.arange(Lc)[:, None, None], jnp.arange(Lc)[:, None]
        cand_zero = jnp.zeros(
            (Lc, K, min(M_cand, n_cl * self.cl_mem.shape[2] if n_cl > 0 else self.col_local.shape[1])), jnp.int32
        )
        z_sel = (jnp.zeros((Lc, K, M_rows), jnp.int64), jnp.zeros((Lc, K, M_rows)), jnp.zeros((Lc, K, M_rows, 3)))

        def plane_values(X, pl):
            x, n = X[:, :, :, None, :], pl[:, :, None, :, :]
            return x[..., 0] * n[..., 0] + x[..., 1] * n[..., 1] + x[..., 2] * n[..., 2] + n[..., 3]

        def deepest(V, mask, wd, hc, c_out):
            vfull = jnp.max(V, -1)

            def no_exit(_):
                val, j = model_mod.smallest(jnp.where(mask, vfull, jnp.inf), M_rows)
                return val, j, jnp.argmax(jnp.take_along_axis(V, j[..., None], 2), -1)

            if not st.exit_plane_depth > 0:
                return no_exit(None)

            def general(_):
                hfull = jnp.argmax(V, -1)
                w = jnp.take_along_axis(jnp.broadcast_to(wd[:, :, None], V.shape), hfull[..., None], -1)[..., 0]
                vlink = jnp.take_along_axis(V, jnp.broadcast_to(hc[:, :, None, None], V.shape[:3] + (1,)), -1)[..., 0]
                use = (-vfull > st.exit_plane_depth * w) & c_out[:, :, None]
                val, j = model_mod.smallest(jnp.where(mask, jnp.where(use, vlink, vfull), jnp.inf), M_rows)
                return val, j, jnp.take_along_axis(jnp.where(use, hc[:, :, None], hfull), j, -1)

            return jax.lax.cond(
                jnp.any((-vfull > st.exit_plane_depth * jnp.min(wd, -1)[:, :, None]) & c_out[:, :, None]),
                general,
                no_exit,
                None,
            )

        def link_pose_centers(Pq):
            T_l = Pq[col_link]
            return T_l[:, :3, :3], T_l[:, :3, 3], jnp.einsum("lij,lj->li", T_l[:, :3, :3], col_center) + T_l[:, :3, 3]

        def raw_bounds(cw, planes, part_ok):
            return jnp.where(
                part_ok[None] > 0,
                jnp.max((cw @ planes[..., :3].reshape(P * H, 3).T).reshape(Lc, P, H) + planes[..., 3][None], -1)
                - col_radius[:, None],
                jnp.inf,
            )

        def eval_pts(R_l, t_l, pl, wd, hc, c_out, pts_l, cmask, cand_i64):
            V = plane_values(
                jnp.einsum("lij,lkmsj->lkmsi" if pts_l.ndim == 5 else "lij,lksj->lksi", R_l, pts_l)
                + t_l[:, None, None, :],
                pl,
            )
            val, j, h_idx = deepest(V, cmask, wd, hc, c_out)
            return (
                V,
                jnp.take_along_axis(cand_i64, j, -1),
                val,
                jnp.take_along_axis(pl[:, :, None, :, :3], h_idx[..., None, None], 3)[..., 0, :],
            )

        def select_full(Pq, fr):
            planes = fr["planes"]
            R_l, t_l, cw = link_pose_centers(Pq)
            raw_vb = (cw @ planes[..., :3].reshape(P * H, 3).T).reshape(Lc, P, H) + planes[..., 3][None]
            vb_k, pid = model_mod.smallest(
                jnp.where(fr["part_ok"][None] > 0, jnp.max(raw_vb, -1) - col_radius[:, None], jnp.inf), K
            )
            near, pl, wd, vc = jnp.any(vb_k < st.pen_query), planes[pid], fr["widths"][pid], raw_vb[lix_col, pid]

            def samples(_):
                if n_cl > 0:
                    _, cid = model_mod.smallest(
                        jnp.where(
                            cl_radius[:, None] >= 0,
                            jnp.max(
                                plane_values((jnp.einsum("lij,lcj->lci", R_l, cl_center) + t_l[:, None])[:, None], pl),
                                -1,
                            )
                            - cl_radius[:, None],
                            jnp.inf,
                        ),
                        n_cl,
                    )
                    cand, cmask, pts_l = (
                        cl_mem[lix_grid, cid].reshape(Lc, K, -1),
                        cl_mask[lix_grid, cid].reshape(Lc, K, -1),
                        cl_local[lix_grid, cid].reshape(Lc, K, -1, 3),
                    )
                else:
                    cand = jnp.broadcast_to(
                        jnp.arange(col_local.shape[1], dtype=jnp.int64)[None, None], (Lc, K, col_local.shape[1])
                    )
                    cmask, pts_l = (
                        jnp.broadcast_to(col_mask[:, None], (Lc, K, col_local.shape[1])),
                        jnp.broadcast_to(col_local[:, None], (Lc, K, col_local.shape[1], 3)),
                    )
                V, s_idx, val, nrm = eval_pts(
                    R_l, t_l, pl, wd, jnp.argmax(vc, -1), jnp.max(vc, -1) > 0, pts_l, cmask, cand
                )
                mc = min(M_cand, pts_l.shape[2])
                return (
                    s_idx,
                    val,
                    nrm,
                    (
                        jnp.take_along_axis(
                            cand, model_mod.smallest(jnp.where(cmask, jnp.max(V, -1), jnp.inf), mc)[1], -1
                        )
                        if mc < pts_l.shape[2]
                        else cand
                    ).astype(jnp.int32),
                )

            s_idx, val, nrm, cand_sub = jax.lax.cond(near, samples, lambda _: (*z_sel, cand_zero), None)
            return dict(
                s_idx=s_idx,
                val=val,
                nrm=nrm,
                ok=(vb_k < st.pen_query)[..., None] & (val < st.pen_query),
                near=near,
                pid=pid.astype(jnp.int32),
                cid=cand_sub,
            )

        def select_cached(Pq, fr, pid, cand_sub):
            R_l, t_l, cw = link_pose_centers(Pq)
            pl = fr["planes"][pid]
            vc = (cw[:, None, None, :] * pl[..., :3]).sum(-1) + pl[..., 3]
            max_vc = jnp.max(vc, -1)
            vb_k = jnp.where(
                jnp.take_along_axis(jnp.broadcast_to(fr["part_ok"][None], (Lc, P)), pid, -1) > 0,
                max_vc - col_radius[:, None],
                jnp.inf,
            )
            near = jnp.any(vb_k < st.pen_query)
            _, s_idx, val, nrm = jax.lax.cond(
                near,
                lambda _: eval_pts(
                    R_l,
                    t_l,
                    pl,
                    fr["widths"][pid],
                    jnp.argmax(vc, -1),
                    max_vc > 0,
                    col_local[lix_grid, cand_sub],
                    col_mask[lix_grid, cand_sub],
                    cand_sub.astype(jnp.int64),
                ),
                lambda _: (jnp.zeros((Lc, K, cand_sub.shape[-1], H)), *z_sel),
                None,
            )
            return dict(
                s_idx=s_idx,
                val=val,
                nrm=nrm,
                ok=(vb_k < st.pen_query)[..., None] & (val < st.pen_query),
                near=near,
                pid=pid,
                cid=cand_sub,
            )

        def frame_near(Pq, fr):
            return jnp.any(raw_bounds(link_pose_centers(Pq)[2], fr["planes"], fr["part_ok"]) < st.pen_query + 0.010)

        return col_link, col_local, Lc, K, M_rows, cand_zero, select_full, select_cached, frame_near

    def _scan_engine(
        self, P: int, H: int, st: InteractionMeshSettings | None = None, *, wrist: bool = False, framed: bool = False
    ):
        st = self.settings if st is None else st
        key = ("frames", P, H, bool(wrist)) if framed else ("im", self._engine_settings_key(st), P, H)
        if (eng := self._compiled.lookup(key)) is not None:
            return eng
        self._compiled.make_room()
        import elastiqp.jax as eqp

        m, nj = self.model, self.model.n_joints
        nq, kp_link = 6 + nj, jnp.asarray(self.kp_link)
        lo_def = jnp.asarray(np.r_[np.full(3, -st.wrist_t_limit), np.full(3, -st.wrist_r_limit), np.asarray(m.q_lower)])
        hi_def = jnp.asarray(np.r_[np.full(3, st.wrist_t_limit), np.full(3, st.wrist_r_limit), np.asarray(m.q_upper)])
        wrist_w = jnp.asarray(np.r_[np.full(3, st.wrist_t_weight), np.full(3, st.wrist_r_weight), np.zeros(nj)])
        col_link, col_local, Lc, K, M_rows, cand_zero, select_full, select_cached, frame_near = (
            self._part_collision_ops(P, H, st)
        )
        cap_link, cap_p0, cap_p1, cap_r = (
            jnp.asarray(m.cap_link),
            jnp.asarray(m.cap_p0),
            jnp.asarray(m.cap_p1),
            jnp.asarray(m.cap_r),
        )
        ci, cj = jnp.asarray(self._self_pairs[:, 0]), jnp.asarray(self._self_pairs[:, 1])
        n_pen, n_self = Lc * K * M_rows, len(self._self_pairs)
        n_pen_qp = min(n_pen, int(st.max_pen_rows)) if st.max_pen_rows > 0 else n_pen
        n_self_qp = min(n_self, int(st.max_self_rows)) if st.max_self_rows > 0 else n_self
        n_self_cand, n_pen_trim = min(n_self, max(n_self_qp + 8, 24)), min(24, n_pen_qp)
        edge_w, e0, e1 = (
            1.0 / math.sqrt(len(CHAIN_EDGES)),
            jnp.asarray(CHAIN_EDGES[:, 0]),
            jnp.asarray(CHAIN_EDGES[:, 1]),
        )
        fm, ruiz_flag, eye_box = self._fast_model(), bool(st.qp_ruiz), jnp.vstack([jnp.eye(nq), -jnp.eye(nq)])
        iters_far, it_clean = int(st.iters_far), int(st.iters_smooth_clean)

        def kin(q):
            R = euler_xyz(q[3:6])
            P_l, Jv, Jw, O = fm.kin(jnp.concatenate([q[:3], rmat_to_quat(R), q[6:]]))
            c, s_ = jnp.cos(q[3:6]), jnp.sin(q[3:6])
            E = R.T @ jnp.stack(
                [
                    jnp.array([1.0, 0.0, 0.0]),
                    jnp.array([0.0, c[0], s_[0]]),
                    jnp.array([s_[1], -s_[0] * c[1], c[0] * c[1]]),
                ],
                1,
            )
            JvB, JwB = Jv.at[:, :, 3:6].set(Jv[:, :, 3:6] @ E), Jw.at[:, :, 3:6].set(Jw[:, :, 3:6] @ E)
            return P_l, (lambda l, p: JvB[l] - model_mod.skew(p - O[l]) @ JwB[l]), JvB, JwB, O

        def build(q, q_prev, fr, w_bone, w_lap, w_self, use_cache, cache):
            Pq, jpt, JvB, JwB, O = kin(q)
            pid_c, cid_c, sc_c = cache
            sel = jax.lax.cond(
                use_cache, lambda _: select_cached(Pq, fr, pid_c, cid_c), lambda _: select_full(Pq, fr), None
            )
            kp = Pq[kp_link][:, :3, 3]
            Jkp, R0 = jpt(kp_link, kp), Pq[0][:3, :3]
            e, dJ = (kp[e1] - kp[e0]) @ R0, Jkp[e1] - Jkp[e0]
            Je = (
                (R0[0, :, None] * dJ[:, 0:1, :] + R0[1, :, None] * dJ[:, 1:2, :] + R0[2, :, None] * dJ[:, 2:3, :])
                .at[:, :, :6]
                .set(0.0)
            )
            n = jnp.sqrt(jnp.sum(e * e, -1) + 1e-24)
            d = e / n[:, None]
            rb, Jb = (
                edge_w * (d - fr["d_src"]).reshape(-1),
                edge_w
                * ((Je - d[:, :, None] * jnp.sum(d[:, :, None] * Je, axis=1)[:, None, :]) / n[:, None, None]).reshape(
                    -1, nq
                ),
            )
            Jk = jnp.moveaxis(Jkp, 1, 0)
            AtA_Jk, res_l = fr["AtA"][None] @ Jk, fr["AtA"] @ kp + fr["AtC"]
            Hl, cl, ws = (
                sum(Jk[i].T @ AtA_Jk[i] for i in range(3)),
                sum(Jk[i].T @ res_l[:, i] for i in range(3)),
                fr["w_smooth"],
            )
            Hm, c = (
                w_bone * Jb.T @ Jb + w_lap * Hl + jnp.diag(ws + wrist_w + 1e-12),
                w_bone * Jb.T @ rb + w_lap * cl + ws * (q - q_prev) + wrist_w * q,
            )
            okp = sel["ok"].reshape(n_pen)
            hp = jnp.where(okp, (sel["val"] + st.pen_tolerance).reshape(n_pen), 1.0)
            if n_pen_qp < n_pen:
                _, rows = jax.lax.top_k(-hp, n_pen_qp)
                hp, okp = hp[rows], okp[rows]
            else:
                rows = jnp.arange(n_pen)

            def pen_rows(_):
                lr = rows // (K * M_rows)
                ll, pts_r, n_r = (
                    col_link[lr],
                    col_local[lr, sel["s_idx"].reshape(n_pen)[rows]],
                    sel["nrm"].reshape(n_pen, 3)[rows],
                )
                X = jnp.einsum("rij,rj->ri", Pq[ll][:, :3, :3], pts_r) + Pq[ll][:, :3, 3]
                return jnp.where(
                    okp[:, None],
                    -(
                        jnp.sum(n_r[:, :, None] * JvB[ll], 1)
                        + jnp.sum(jnp.cross(X - O[ll], n_r)[:, :, None] * JwB[ll], 1)
                    ),
                    0.0,
                )

            Gp = jax.lax.cond(sel["near"], pen_rows, lambda _: jnp.zeros((len(rows), nq)), None)

            def eval_self_pairs(idx_s):
                Tc, ci_s, cj_s = Pq[cap_link], ci[idx_s], cj[idx_s]
                p0, p1 = (
                    jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p0) + Tc[:, :3, 3],
                    jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p1) + Tc[:, :3, 3],
                )
                sa, tb = model_mod.segment_params(p0[ci_s], p1[ci_s], p0[cj_s], p1[cj_s])
                pa, pb = p0[ci_s] + sa[:, None] * (p1[ci_s] - p0[ci_s]), p0[cj_s] + tb[:, None] * (p1[cj_s] - p0[cj_s])
                dist = jnp.sqrt(jnp.sum((pa - pb) ** 2, -1) + 1e-24)
                return (
                    dist - cap_r[ci_s] - cap_r[cj_s] - 2.0 * st.self_margin,
                    pa - pb,
                    dist,
                    pa,
                    pb,
                    cap_link[ci_s],
                    cap_link[cj_s],
                )

            def eval_self(_):
                def full_self(_):
                    res_s = eval_self_pairs(jnp.arange(n_self, dtype=jnp.int32))
                    sc_new = (
                        jax.lax.top_k(-res_s[0], n_self_cand)[1].astype(jnp.int32)
                        if n_self_cand < n_self
                        else jnp.arange(n_self_cand, dtype=jnp.int32)
                    )
                    return (*(a[sc_new] for a in res_s), sc_new) if n_self_cand < n_self else (*res_s, sc_new)

                phi, diff, dist, pa, pb, la_a, lb_a, sc_out = jax.lax.cond(
                    use_cache & (n_self_cand < n_self), lambda _: (*eval_self_pairs(sc_c), sc_c), full_self, None
                )
                oks = phi < st.self_band
                any_s, hs_all = jnp.any(oks), jnp.where(oks, phi + st.self_tolerance, 1.0)
                srows = model_mod.smallest(hs_all, n_self_qp)[1] if n_self_qp < n_self_cand else jnp.arange(n_self_cand)
                hs_q, oks_q, nh, pa_q, pb_q, la, lb_ = (
                    hs_all[srows],
                    oks[srows],
                    diff[srows] / dist[srows][:, None],
                    pa[srows],
                    pb[srows],
                    la_a[srows],
                    lb_a[srows],
                )
                Gs_q = jax.lax.cond(
                    any_s,
                    lambda _: jnp.where(
                        oks_q[:, None],
                        -(
                            jnp.sum(nh[:, :, None] * (JvB[la] - JvB[lb_]), 1)
                            + jnp.sum(
                                jnp.cross(pa_q - O[la], nh)[:, :, None] * JwB[la]
                                - jnp.cross(pb_q - O[lb_], nh)[:, :, None] * JwB[lb_],
                                1,
                            )
                        ),
                        0.0,
                    ),
                    lambda _: jnp.zeros((n_self_qp, nq)),
                    None,
                )
                return Gs_q, hs_q, any_s, sc_out

            Gs, hs, any_self, sc_next = jax.lax.cond(
                w_self > 0,
                eval_self,
                lambda _: (jnp.zeros((n_self_qp, nq)), jnp.ones(n_self_qp), jnp.zeros((), bool), sc_c),
                None,
            )
            lb, ub = (
                jnp.maximum(-st.step_size, (fr["lo"] if framed else lo_def) - q),
                jnp.minimum(st.step_size, (fr["hi"] if framed else hi_def) - q),
            )
            sel = {
                **sel,
                "any_self": any_self,
                "okp_trim": ~okp[n_pen_trim] if n_pen_trim < n_pen_qp else jnp.zeros((), bool),
            }
            if wrist:

                def u_fn(e):
                    return euler_xyz(e).T @ fr["wrist_g"]

                val = fr["wrist_n"] @ u_fn(q[3:6]) - fr["wrist_b"]
                act = (val > -st.wrist_band) & (fr["wrist_on"] > 0)
                sel = {
                    **sel,
                    "Gw": jnp.where(
                        act[:, None], jnp.zeros((4, nq)).at[:, 3:6].set(fr["wrist_n"] @ jax.jacfwd(u_fn)(q[3:6])), 0.0
                    ),
                    "hw": jnp.where(act, -val - st.wrist_margin, 1.0),
                    "wrist_any": jnp.any(act),
                }
            return Hm, c, Gp, Gs, hp, hs, lb, ub, sel, (sel["pid"], sel["cid"], sc_next)

        pen = jnp.concatenate([jnp.full(n_pen_qp + n_self_qp, st.row_penalty), jnp.full(2 * nq, 1e3 * st.row_penalty)])
        pen_trim = jnp.concatenate([jnp.full(n_pen_trim, st.row_penalty), jnp.full(2 * nq, 1e3 * st.row_penalty)])
        pen_w = jnp.concatenate(
            [jnp.full(n_pen_qp + n_self_qp + 4, st.row_penalty), jnp.full(2 * nq, 1e3 * st.row_penalty)]
        )

        def qp_step(q, q_prev, fr, w_bone, w_lap, w_self, use_cache, cache):
            Hm, c, Gp, Gs, hp, hs, lb, ub, sel, new_cache = build(
                q, q_prev, fr, w_bone, w_lap, w_self, use_cache, cache
            )
            dq_b, kkt_b = model_mod.solve_box_kkt(Hm, c, lb, ub, st.qp_tol)
            wrist_ok = ((~sel["wrist_any"]) | jnp.all(sel["Gw"] @ dq_b <= sel["hw"] + st.qp_tol)) if wrist else True

            def admm_fallback(_):
                G, h, hbox = jnp.concatenate([Gp, Gs]), jnp.concatenate([hp, hs]), jnp.concatenate([ub, -lb])
                Ga, ha = jnp.concatenate([G, eye_box]), jnp.concatenate([h, hbox])

                def solve_eq(G_m, h_v, p_v):
                    return eqp.solve(Hm, c, G_m, h_v, penalty=p_v, eps_abs=st.qp_tol, ruiz=ruiz_flag).x

                def with_obj(_):
                    return (
                        jax.lax.cond(
                            sel["okp_trim"] & ~sel["any_self"],
                            lambda _: solve_eq(
                                jnp.concatenate([Gp[:n_pen_trim], eye_box]),
                                jnp.concatenate([hp[:n_pen_trim], hbox]),
                                pen_trim,
                            ),
                            lambda _: solve_eq(Ga, ha, pen),
                            None,
                        )
                        if n_pen_trim < n_pen_qp
                        else solve_eq(Ga, ha, pen)
                    )

                def plain(_):
                    return jax.lax.cond(
                        sel["near"], with_obj, lambda _: solve_eq(Ga[n_pen_qp:], ha[n_pen_qp:], pen[n_pen_qp:]), None
                    )

                if not wrist:
                    return plain(None)
                Gx, hx = jnp.concatenate([G, sel["Gw"], eye_box]), jnp.concatenate([h, sel["hw"], hbox])
                return jax.lax.cond(
                    sel["wrist_any"],
                    lambda _: jax.lax.cond(
                        sel["near"],
                        lambda _: solve_eq(Gx, hx, pen_w),
                        lambda _: solve_eq(Gx[n_pen_qp:], hx[n_pen_qp:], pen_w[n_pen_qp:]),
                        None,
                    ),
                    plain,
                    None,
                )

            dq = jax.lax.cond(
                kkt_b
                & ((~sel["near"]) | jnp.all(Gp @ dq_b <= hp + st.qp_tol))
                & ((~sel["any_self"]) | jnp.all(Gs @ dq_b <= hs + st.qp_tol))
                & wrist_ok,
                lambda _: dq_b,
                admm_fallback,
                None,
            )
            return jnp.clip(dq, lb, ub), sel, new_cache

        cache_zero = (jnp.zeros((Lc, K), jnp.int32), cand_zero, jnp.arange(n_self_cand, dtype=jnp.int32))

        def loop(q0, q_prev, fr, max_it, w_bone, w_lap, w_self, first):
            lo_f, hi_f = (fr["lo"], fr["hi"]) if framed else (lo_def, hi_def)

            def body(c):
                q, i, _, _, cache = c
                dq, sel, new_cache = qp_step(q, q_prev, fr, w_bone, w_lap, w_self, (i > 0) & ~first, cache)
                qn = jnp.clip(q + dq, lo_f, hi_f)
                return (
                    qn,
                    i + 1,
                    jnp.linalg.norm(qn - q) < st.convergence,
                    -jnp.min(jnp.where(sel["ok"], sel["val"], jnp.inf)),
                    new_cache,
                )

            q, n, _, pen_v, _ = jax.lax.while_loop(
                lambda c: (c[1] < max_it) & ~c[2],
                body,
                (q0, jnp.zeros((), jnp.int32), jnp.zeros((), bool), jnp.zeros(()), cache_zero),
            )
            return q, n, pen_v

        def step(carry, fr):
            q_prev, prev_pen = carry
            first = fr["first"] > 0
            q1, n1, _ = jax.lax.cond(
                fr["s1_iters"] > 0,
                lambda _: loop(q_prev, q_prev, fr, fr["s1_iters"], st.warmup_weight, 0.0, 0.0, first),
                lambda _: (q_prev, jnp.zeros((), jnp.int32), jnp.zeros(())),
                None,
            )
            s2_iters = fr["s2_iters"]
            if it_clean > 0:
                s2_iters = jnp.where(
                    fr["is_clean_step"] & (prev_pen <= ((st.pen_tolerance + 3e-4) if framed else 5e-4)),
                    jnp.minimum(s2_iters, jnp.int32(it_clean)),
                    s2_iters,
                )
            if iters_far > 0:
                is_near = jax.lax.cond(
                    first,
                    lambda _: jnp.ones((), bool),
                    lambda _: frame_near(
                        m.poses(jnp.concatenate([q1[:3], rmat_to_quat(euler_xyz(q1[3:6])), q1[6:]])), fr
                    ),
                    None,
                )
                s2_iters = jnp.where(first, s2_iters, jnp.where(is_near, s2_iters, jnp.int32(iters_far)))
            q2, n2, pen_v = loop(q1, q_prev, fr, s2_iters, st.pose_prior_weight, st.laplacian_weight, 1.0, first)
            return (q2, jnp.where(jnp.isfinite(pen_v), jnp.maximum(pen_v, 0.0), 0.0)), (q2, n1, n2, 1e3 * pen_v)

        q_home, rec0 = (
            jnp.clip(jnp.zeros(nq), lo_def, hi_def),
            (jnp.zeros(nq), jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32), jnp.zeros(())),
        )

        @jax.jit
        def chunk_fn(carry, frs, mask):
            def f(c, inp):
                fr, mk = inp
                c_in = (
                    (jnp.where(fr["warm"] > 0, fr["q_warm"], c[0]), jnp.where(fr["warm"] > 0, jnp.inf, c[1]))
                    if framed
                    else c
                )
                return jax.lax.cond(mk, lambda _: step(c_in, fr), lambda _: (c, rec0), None)

            return jax.lax.scan(f, carry, (frs, mask))

        eng = self._compiled[key] = {
            "chunk": chunk_fn,
            "q_home": (q_home, jnp.inf if framed else jnp.zeros(())),
            "nq": nq,
            "lo": np.asarray(lo_def),
            "hi": np.asarray(hi_def),
        }
        return eng

    def _depth_engine(self, P: int, H: int):
        if (eng := self._compiled.lookup(("depth", P, H))) is not None:
            return eng
        self._compiled.make_room()
        m, select_full = self.model, self._part_collision_ops(P, H, self.settings)[6]

        @jax.jit
        def depth(qs, frs, mask):
            def f(_, inp):
                q, fr, mk = inp
                return None, jax.lax.cond(
                    mk,
                    lambda _: (
                        -jnp.min(
                            jnp.where(
                                (
                                    s := select_full(
                                        m.poses(jnp.concatenate([q[:3], rmat_to_quat(euler_xyz(q[3:6])), q[6:]])), fr
                                    )
                                )["ok"],
                                s["val"],
                                jnp.inf,
                            )
                        )
                    ),
                    lambda _: jnp.full((), -jnp.inf),
                    None,
                )

            return jax.lax.scan(f, None, (qs, frs, mask))[1]

        eng = self._compiled[("depth", P, H)] = {"depth": depth}
        return eng

    @staticmethod
    def _run_chunks(eng: dict, fr: dict, F: int, carry: Any = None) -> tuple[tuple[np.ndarray, ...], float, float]:
        frs, mask, n_chunks = _chunked(fr, F)
        t_c = time.perf_counter()
        if not eng.get("warm"):
            jax.block_until_ready(eng["chunk"](eng["q_home"], {k: v[:CHUNK] for k, v in frs.items()}, mask[:CHUNK]))
            eng["warm"] = True
        compile_s, t0, carry, outs = (
            time.perf_counter() - t_c,
            time.perf_counter(),
            (eng["q_home"] if carry is None else carry),
            [],
        )
        for c in range(n_chunks):
            s = slice(c * CHUNK, (c + 1) * CHUNK)
            carry, rec = eng["chunk"](carry, {k: v[s] for k, v in frs.items()}, mask[s])
            outs.append(rec)
        outs = jax.block_until_ready(outs)
        return (
            tuple(np.concatenate([np.asarray(o[i]) for o in outs])[:F] for i in range(4)),
            time.perf_counter() - t0,
            compile_s,
        )

    def solve_frames(
        self,
        data: dict,
        *,
        lo: np.ndarray | None = None,
        hi: np.ndarray | None = None,
        q_warm: np.ndarray | None = None,
        warm: np.ndarray | None = None,
        wrist: dict | None = None,
        q_start: np.ndarray | None = None,
    ) -> dict:
        """Solve the frames of :meth:`frame_data` (built with ``frames`` / ``palm_frame``) in their order, each one
        after the entry before it. ``lo`` / ``hi`` ``[F, nq]``: per-frame bounds of ``q_solver`` (default: the
        settings').
        """
        st, fr = self.settings, dict(data["fr"])
        F, (P, H) = len(fr["first"]), fr["planes"].shape[1:3]
        eng = self._scan_engine(P, H, st, wrist=wrist is not None, framed=True)
        nq, first_b, warm_a = (
            eng["nq"],
            fr["first"] > 0,
            (np.zeros(F) if warm is None else np.asarray(warm, np.float64)),
        )
        is_sm, is_cl = (
            np.asarray(fr.get("is_smooth", np.zeros(F, bool)), bool) & (warm_a <= 0),
            np.asarray(fr.get("is_clean_step", np.zeros(F, bool)), bool) & (warm_a <= 0),
        )
        s2_base = np.where(first_b, int(st.iters_first), int(st.iters)).astype(np.int32)
        fr.update(
            s1_iters=np.where(first_b, int(st.warmup_iters_first), int(st.warmup_iters)).astype(np.int32),
            s2_iters=np.where(is_sm & (st.iters_smooth > 0), int(st.iters_smooth), s2_base).astype(np.int32),
            is_smooth=is_sm,
            is_clean_step=is_cl,
            warm=warm_a,
            lo=np.broadcast_to(eng["lo"], (F, nq)) if lo is None else np.asarray(lo, np.float64),
            hi=np.broadcast_to(eng["hi"], (F, nq)) if hi is None else np.asarray(hi, np.float64),
            q_warm=np.zeros((F, nq)) if q_warm is None else np.asarray(q_warm, np.float64),
        )
        if wrist is not None:
            fr.update(
                wrist_n=wrist["n"], wrist_b=wrist["b"], wrist_g=wrist["g"], wrist_on=np.asarray(wrist["on"], np.float64)
            )
        (qs, n1, n2, pen_mm), scan_s, compile_s = self._run_chunks(
            eng, fr, F, None if q_start is None else (jnp.asarray(q_start, jnp.float64), jnp.inf)
        )
        return {"q": qs, "n1": n1, "n2": n2, "pen_mm": pen_mm, "scan_s": scan_s, "compile_s": compile_s}

    def frame_depths(
        self, planes: dict, qs: np.ndarray, n_obj: int = 0, wrist: bool = False
    ) -> tuple[np.ndarray, float]:
        """``[F]`` deepest penetration (m; negative: clear by that much, -inf: no link within ``pen_query``) of the hand
        at ``q_solver`` ``qs [F, nq]`` into the parts ``planes`` (:meth:`part_planes` of the same frames), as the
        solve's rows measure it, and the compile seconds (0 once compiled).
        """
        F, (P, H) = len(qs), planes["planes"].shape[1:3]
        eng, (frs, mask, n_chunks) = self._depth_engine(P, H), _chunked({**planes, "q": np.asarray(qs, np.float64)}, F)
        qp, t_c = frs.pop("q"), time.perf_counter()
        if not eng.get("depth_warm"):
            jax.block_until_ready(eng["depth"](qp[:CHUNK], {k: v[:CHUNK] for k, v in frs.items()}, mask[:CHUNK]))
            eng["depth_warm"] = True
        compile_s = time.perf_counter() - t_c
        outs = [
            eng["depth"](
                qp[c * CHUNK : (c + 1) * CHUNK],
                {k: v[c * CHUNK : (c + 1) * CHUNK] for k, v in frs.items()},
                mask[c * CHUNK : (c + 1) * CHUNK],
            )
            for c in range(n_chunks)
        ]
        return np.concatenate([np.asarray(o) for o in jax.block_until_ready(outs)])[:F], compile_s

    def release(self) -> None:
        """Drop the compiled engines (rebuilt, and warmed up again, on the next clip)."""
        from emr.solvers.jax_setup import trim_heap

        for obj in (self, *self._variants.values()):
            obj._compiled.clear()
        self._variants.clear()
        gc.collect()
        jax.clear_caches()
        trim_heap()

    def _fast_model(self):
        if getattr(self, "_fm", None) is None:
            from emr.tasks.dexterous.solver import FastModel

            self._fm = FastModel(self.model)
        return self._fm

    def retarget(
        self,
        keypoints: np.ndarray,
        object_mesh: Any,
        object_poses: np.ndarray,
        parts: Any,
        fps: float = 30.0,
        verbose: bool = False,
        settings: InteractionMeshSettings | None = None,
        *,
        contact_mask: np.ndarray | None = None,
        hand: Any = None,
        force_idle: bool = False,
        thumb_map_path: str | None = None,
    ) -> InteractionMeshResult:
        """Retarget one clip with the Keypoints + Object mesh method (interaction-mesh Laplacian, collision against the
        object parts) and return an InteractionMeshResult.
        """
        st, T_full, t_all = (self.settings if settings is None else settings), len(keypoints), time.perf_counter()
        data = self.frame_data(
            keypoints,
            object_mesh,
            object_poses,
            parts,
            fps,
            settings=st,
            contact_mask=contact_mask,
            force_idle=force_idle,
        )
        if data.get("idle", False):
            prep_s, t_f = time.perf_counter() - t_all, time.perf_counter()
            q_card, q_raw, qs, R_in, o_in = self.fast_kinematic_free_hand(
                keypoints,
                hand=hand,
                sg_window=st.output_sg_window,
                sg_order=st.output_sg_order,
                thumb_map_path=thumb_map_path,
            )
            kin_s = time.perf_counter() - t_f
            timing = {
                "prep_s": prep_s,
                "topology_s": 0.0,
                "compile_s": 0.0,
                "scan_s": 0.0,
                "filter_s": kin_s,
                "solve_s": kin_s,
                "fps": T_full / kin_s if kin_s > 0 else float("inf"),
                "total_s": time.perf_counter() - t_all,
            }
            diag = {
                "stage1_iters_mean": 0.0,
                "stage2_iters_mean": 0.0,
                "stage2_capped_frac": 0.0,
                "solver_pen_mm_max": 0.0,
                "object_parts": 0 if parts is None else int(parts.num_parts),
                "idle_bypass": True,
                "delaunay_frames": 0,
                "solved_frames": 0,
            }
            return InteractionMeshResult(
                q=q_card,
                q_solver=qs,
                palm_rotation=R_in,
                palm_origin=o_in,
                object_points_local=data["obj_local"],
                timing=timing,
                diagnostics=diag,
                q_raw=q_raw,
            )
        geom_key, own_geom = (
            (st.collision_geometry, int(st.samples_per_link), int(st.cluster_size)),
            (self.settings.collision_geometry, int(self.settings.samples_per_link), int(self.settings.cluster_size)),
        )
        eng_owner = (
            self
            if geom_key == own_geom
            else self._variants.setdefault(geom_key, InteractionMeshRetargeter(self.robot, st, self.kmap))
        )
        fr = data["fr"]
        T_s, (P, H) = len(fr["first"]), fr["planes"].shape[1:3]
        eng, timing = (
            eng_owner._scan_engine(P, H, st, wrist=False, framed=False),
            {"prep_s": time.perf_counter() - t_all - data["topology_s"], "topology_s": data["topology_s"]},
        )
        (qs_sub, n1, n2, pen_mm), scan_s, timing["compile_s"] = self._run_chunks(eng, fr, T_s)
        active_idx, t_pchip0 = data.get("active_idx"), time.perf_counter()
        if active_idx is not None and len(active_idx) < T_full:
            from scipy.interpolate import PchipInterpolator

            qs, miss_mask = np.empty((T_full, qs_sub.shape[1]), np.float64), np.ones(T_full, bool)
            qs[active_idx], miss_mask[active_idx] = qs_sub, False
            if len(miss_idx := np.flatnonzero(miss_mask)):
                qs[miss_idx] = PchipInterpolator(active_idx, qs_sub, axis=0)(miss_idx)
        else:
            qs = qs_sub
        timing["scan_s"] = scan_s + (time.perf_counter() - t_pchip0)
        q_raw = np.concatenate(
            [
                data["o_in"] + np.einsum("tij,tj->ti", data["R_in"], qs[:, :3]),
                unwrap_rotvec(_matrix_to_rotvec(data["R_in"] @ _euler_xyz_to_matrix(qs[:, 3:6]))),
                qs[:, 6:],
            ],
            1,
        )
        t_f, win = time.perf_counter(), min(int(st.output_sg_window), T_full if T_full % 2 else T_full - 1)
        q_filtered = (
            savgol_filter(q_raw, window_length=win, polyorder=st.output_sg_order, axis=0, mode="interp")
            if win > st.output_sg_order
            else q_raw
        )
        q_card = self._clip_joints(q_filtered)
        timing["filter_s"] = time.perf_counter() - t_f
        timing["solve_s"] = timing["scan_s"] + timing["topology_s"] + timing["filter_s"]
        timing["fps"], timing["total_s"] = (
            (T_full / timing["solve_s"] if timing["solve_s"] > 0 else float("inf")),
            time.perf_counter() - t_all,
        )
        diag = {
            "stage1_iters_mean": float(n1.mean()),
            "stage2_iters_mean": float(n2.mean()),
            "stage2_capped_frac": float(np.mean(n2[1:] >= fr["s2_iters"][1:])) if T_s > 1 else 0.0,
            "solver_pen_mm_max": float(np.max(pen_mm)),
            "object_parts": int(parts.num_parts),
            "idle_bypass": False,
            "delaunay_frames": int(data.get("delaunay_frames", T_s)),
            "solved_frames": int(T_s),
        }
        if verbose:
            print(
                f"interaction mesh: {T_full} frames, solve {timing['solve_s']:.2f}s ({timing['fps']:.1f} FPS; topology "
                f"{timing['topology_s']:.2f}s), compile {timing['compile_s']:.1f}s"
            )
        return InteractionMeshResult(
            q=q_card,
            q_solver=qs,
            palm_rotation=data["R_in"],
            palm_origin=data["o_in"],
            object_points_local=data["obj_local"],
            timing=timing,
            diagnostics=diag,
            q_raw=q_raw,
            q_filtered=q_filtered,
        )


def _chunked(fr: dict, F: int) -> tuple[dict, np.ndarray, int]:
    n_chunks = max(int(math.ceil(F / CHUNK)), 1)
    pad = n_chunks * CHUNK - F
    frs = {
        k: (np.concatenate([np.asarray(v), np.repeat(np.asarray(v)[-1:], pad, 0)]) if pad else np.asarray(v))
        for k, v in fr.items()
    }
    if pad and "first" in frs:
        frs["first"][F:] = 0.0
    return frs, np.r_[np.ones(F, bool), np.zeros(pad, bool)], n_chunks


def self_gaps_mm(robot: Any, q: np.ndarray) -> np.ndarray:
    """``[T]`` smallest cross-finger capsule gap (mm) of a CARD-layout trajectory."""
    model = model_mod.HandModel.from_robot(robot)
    return np.asarray(jax.jit(jax.vmap(lambda qq: jnp.min(model.self_gaps_mm(model.poses_card(qq)))))(jnp.asarray(q)))


__all__ = [
    "InteractionMeshResult",
    "InteractionMeshRetargeter",
    "KEYPOINT_MAPS",
    "KeypointMap",
    "keypoint_row_weights",
    "laplacian_topology",
    "palm_frame",
    "palm_frames",
    "sample_object_points",
    "self_gaps_mm",
    "strided_topology",
    "unwrap_rotvec",
]
