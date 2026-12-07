"""Contact anchors from hand keypoints and the object mesh (no hand mesh needed).

For inputs that carry only the 21 hand keypoints and the object (the "keypoints + object mesh"
setting of TopoRetarget and OmniRetarget), a finger segment touches the object where its bone
(the segment between two keypoints) comes within ``reach`` of the object surface: the finger's
radius plus a margin. Each such segment gets an anchor of its region at the closest object surface
point, pushing along the inward surface normal; its force falls linearly from 1 at the surface to
0.1 at ``reach``. The palm region uses the palm's centre (mean of the wrist and the four finger
MCPs). Activity is cleaned with a 3-frame median (a one-frame flicker neither starts nor stops a
contact). The anchors then drive EMR's contact terms as the mesh-derived ones (App. I) do.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

from extreme_motion_retargeting.contact.anchors import ContactAnchors
from extreme_motion_retargeting.human.regions import REGIONS

# Bone of each finger segment as OpenPose keypoint indices (wrist 0; thumb 1-4; index 5-8; ...).
_BONES = {
    "thumb": ((1, 2), (2, 3), (3, 4)),
    "index": ((5, 6), (6, 7), (7, 8)),
    "middle": ((9, 10), (10, 11), (11, 12)),
    "ring": ((13, 14), (14, 15), (15, 16)),
    "pinky": ((17, 18), (18, 19), (19, 20)),
}
_SEGMENTS = ("proximal", "middle", "distal")
DEFAULT_REACH_M = 0.012  # finger radius (~8-10 mm on an adult hand) plus a few mm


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
    """:class:`ContactAnchors` over :data:`REGIONS` from keypoints ``[T, 21, 3]`` (world) and the
    object (``object_mesh`` in its frame, ``object_poses [T, 4, 4]`` object-to-world)."""
    kp = np.asarray(keypoints, np.float64)
    T = len(kp)
    R = len(REGIONS)
    c, d, F = np.zeros((T, R, 3)), np.zeros((T, R, 3)), np.zeros((T, R))
    dist = np.full((T, R), np.inf)
    s = np.linspace(0.0, 1.0, samples)
    queries, owners = [], []
    for f, bones in _BONES.items():
        for seg, (a, b) in zip(_SEGMENTS, bones, strict=True):
            r = REGIONS.index(f"{f}_{seg}")
            pts = kp[:, a, None] + s[None, :, None] * (kp[:, b] - kp[:, a])[:, None]  # [T, S, 3]
            queries.append(pts)
            owners.append(np.full(samples, r))
    palm = kp[:, [0, 5, 9, 13, 17]].mean(1, keepdims=True)
    queries.append(palm)
    owners.append(np.asarray([REGIONS.index("palm")]))
    Q = np.concatenate(queries, 1)  # [T, N, 3]
    own = np.concatenate(owners)
    poses = np.asarray(object_poses, np.float64)
    # Nearest surface point from dense area-uniform surface samples (spacing ~1 mm for GRAB
    # objects), much faster than exact point-to-triangle queries; the error is at most the spacing.
    pts_s, tri_s = trimesh.sample.sample_surface(object_mesh, surface_samples, seed=0)
    nrm_s = np.asarray(object_mesh.face_normals)[tri_s]
    tree = cKDTree(pts_s)
    for t in range(T):
        Rw, tw = poses[t, :3, :3], poses[t, :3, 3]
        local = (Q[t] - tw) @ Rw  # world -> object frame
        dd, k = tree.query(local)
        closest, nrm = pts_s[k], nrm_s[k]
        for r in np.unique(own):
            m = np.flatnonzero(own == r)
            j = m[np.argmin(dd[m])]
            if dd[j] < dist[t, r]:
                dist[t, r] = dd[j]
                c[t, r] = closest[j] @ Rw.T + tw
                d[t, r] = -(nrm[j] @ Rw.T)  # into the object
    lim = np.full(R, reach)
    lim[REGIONS.index("palm")] = palm_reach
    active = dist < lim[None]
    active = median_filter(active.astype(np.uint8), size=(3, 1), mode="nearest").astype(bool)
    F = np.where(active, np.clip(1.0 - np.minimum(dist, lim[None]) / lim[None], 0.1, 1.0), 0.0)
    c[~active] = 0.0
    d[~active] = 0.0
    return ContactAnchors(region_names=list(REGIONS), c=c, d=d, F=F, active=active, fps=float(fps),
                          meta={"source": "keypoints", "reach_m": reach, "palm_reach_m": palm_reach})


__all__ = ["DEFAULT_REACH_M", "anchors_from_keypoints"]
