"""Contact anchors from hand keypoints and the object mesh (no hand mesh needed)."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

from extreme_motion_retargeting.contact.anchors import ContactAnchors
from extreme_motion_retargeting.human.regions import FINGER_KEYPOINTS, REGIONS

DEFAULT_REACH_M = 0.012


def anchors_from_keypoints(
    keypoints: np.ndarray,
    object_mesh: trimesh.Trimesh,
    object_poses: np.ndarray,
    *,
    fps: float = 30.0,
    reach: float = DEFAULT_REACH_M,
    palm_reach: float = 0.02,
    samples: int = 5,
    surface_samples: int = 60000,
) -> ContactAnchors:
    """:class:`ContactAnchors` over :data:`REGIONS` from keypoints ``[T, 21, 3]`` (world) and the object
    (``object_mesh`` in its frame, ``object_poses [T, 4, 4]`` object-to-world).
    """
    kp, poses, s = (
        np.asarray(keypoints, np.float64),
        np.asarray(object_poses, np.float64),
        np.linspace(0.0, 1.0, samples)[None, :, None],
    )
    T, R = len(kp), len(REGIONS)
    segs = [
        (REGIONS.index(f"{f}_{seg}"), a, b)
        for f, (mcp, pip, dip, tip) in FINGER_KEYPOINTS.items()
        for seg, a, b in (("proximal", mcp, pip), ("middle", pip, dip), ("distal", dip, tip))
    ]
    Q = np.concatenate(
        [
            *(kp[:, a, None] + s * (kp[:, b] - kp[:, a])[:, None] for _, a, b in segs),
            kp[:, [0, 5, 9, 13, 17]].mean(1, keepdims=True),
        ],
        axis=1,
    )
    own = np.r_[np.repeat([r for r, _, _ in segs], samples), REGIONS.index("palm")]
    c, d, dist = np.zeros((T, R, 3)), np.zeros((T, R, 3)), np.full((T, R), np.inf)
    pts_s, tri_s = trimesh.sample.sample_surface(object_mesh, surface_samples, seed=0)
    nrm_s, tree, uniq_r = (
        np.asarray(object_mesh.face_normals)[tri_s],
        cKDTree(pts_s),
        [(r, np.flatnonzero(own == r)) for r in np.unique(own)],
    )
    for t in range(T):
        Rw, tw = poses[t, :3, :3], poses[t, :3, 3]
        dd, k = tree.query((Q[t] - tw) @ Rw)
        for r, m in uniq_r:
            j = m[np.argmin(dd[m])]
            dist[t, r], c[t, r], d[t, r] = dd[j], pts_s[k[j]] @ Rw.T + tw, -(nrm_s[k[j]] @ Rw.T)
    lim = np.where(np.arange(R) == REGIONS.index("palm"), palm_reach, reach)
    active = median_filter((dist < lim[None]).astype(np.uint8), size=(3, 1), mode="nearest").astype(bool)
    F = np.where(active, np.clip(1.0 - np.minimum(dist, lim[None]) / np.maximum(lim[None], 1e-12), 0.1, 1.0), 0.0)
    c[~active], d[~active] = 0.0, 0.0
    return ContactAnchors(
        region_names=list(REGIONS),
        c=c,
        d=d,
        F=F,
        active=active,
        fps=float(fps),
        meta={"source": "keypoints", "reach_m": reach, "palm_reach_m": palm_reach},
    )


__all__ = ["DEFAULT_REACH_M", "anchors_from_keypoints"]
