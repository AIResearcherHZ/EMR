"""Fit of the standard skeleton's head onto a robot head: corresponding head points for hand_first.

The human side is the SMPL-X neutral model at rest (zero shape, zero pose): its head (vertices skinned
mostly to the head, jaw and eye joints, above the neck) and named points on it (the head joint, the eyes,
the jaw joint, the nose tip, the crown, the back of the head, the ears, the chin). The robot side is the
robot's head mesh above its neck, in the torso frame at the zero pose (x forward, y left, z up). The two
heads' bounding boxes are aligned axis by axis (a scale per axis and a shift), and the named points are
carried onto the robot head with that map. A robot head is not a scaled human head (G1: a visor on a
stalk; H2: a wider, flatter face), so the head joint's place under the skull, or the eyes' place in the
face, cannot be read from the head mesh's centre or its forward-most point; the per-axis fit puts them
where the standard head has them relative to its own extent.

Labelled points in the robot config (``head_landmarks``, :func:`robot_head_landmarks`) take precedence
over the fit, point by point; the fit is the fallback for a robot without labels.

The human's points in a clip follow its head joint: their rest offsets from the head joint (SMPL-X model
frame: y up, z forward, x left; the clip bodies' rest frame) turned by the head's rotation, scaled by the
subject's eye distance from the head joint over the neutral model's.
"""

from __future__ import annotations

from typing import Any

import numpy as np

HEAD_POINTS = ("head", "left_eye", "right_eye", "jaw", "nose", "crown", "back", "left_ear", "right_ear", "chin")
_SMPLX_JOINTS = {"neck": 12, "head": 15, "jaw": 22, "left_eye": 23, "right_eye": 24}
_CACHE: dict[str, Any] = {}


def _neck_cut(up: np.ndarray, side: np.ndarray, lower_frac: float = 0.5, band: float = 0.01) -> float:
    """Height of the narrowest 2 cm slice (sideways extent) in the lower ``lower_frac`` of a head + neck."""
    lo, hi = float(up.min()), float(up.max())
    zs = np.arange(lo + band, lo + lower_frac * (hi - lo), 0.005)
    widths = []
    for z in zs:
        m = np.abs(up - z) < band
        widths.append(np.ptp(side[m]) if m.sum() > 3 else np.inf)
    return float(zs[int(np.argmin(widths))]) if len(zs) else lo


def smplx_head() -> dict[str, Any]:
    """The standard head (SMPL-X neutral, rest): ``points`` (name -> [3], model frame), ``box`` (min, max of
    the head above the neck, model frame) and the joints' rest positions."""
    if "smplx" in _CACHE:
        return _CACHE["smplx"]
    from extreme_motion_retargeting.human.smplx import create_body_model

    model = create_body_model("neutral")
    v = model.v_template.detach().cpu().numpy().astype(np.float64)
    J = (model.J_regressor.detach().cpu().numpy() @ v).astype(np.float64)
    w = model.lbs_weights.detach().cpu().numpy()
    owner = np.argmax(w, axis=1)
    hv = v[np.isin(owner, [_SMPLX_JOINTS[k] for k in ("neck", "head", "jaw", "left_eye", "right_eye")])]
    cut = _neck_cut(hv[:, 1], hv[:, 0])
    head = hv[hv[:, 1] >= cut]
    hj = J[_SMPLX_JOINTS["head"]]
    front = head[head[:, 2] > hj[2] + 0.03]
    pts = {
        "head": hj, "jaw": J[_SMPLX_JOINTS["jaw"]],
        "left_eye": J[_SMPLX_JOINTS["left_eye"]], "right_eye": J[_SMPLX_JOINTS["right_eye"]],
        "nose": head[np.argmax(head[:, 2])], "crown": head[np.argmax(head[:, 1])], "back": head[np.argmin(head[:, 2])],
        "left_ear": head[np.argmax(head[:, 0])], "right_ear": head[np.argmin(head[:, 0])],
        "chin": front[np.argmin(front[:, 1])],
    }
    out = {"points": pts, "box": (head.min(0), head.max(0)), "eye_dist": float(np.linalg.norm(
        0.5 * (pts["left_eye"] + pts["right_eye"]) - hj))}
    _CACHE["smplx"] = out
    return out


def _to_robot_axes(p: np.ndarray) -> np.ndarray:
    """SMPL-X model frame (x left, y up, z forward) -> robot frame axes (x forward, y left, z up)."""
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[..., 2], p[..., 0], p[..., 1]], axis=-1)


def fit_head_points(robot_pts: np.ndarray) -> dict[str, np.ndarray]:
    """The standard head's points on the robot head (``robot_pts``: its mesh vertices in the torso frame at
    the zero pose): the boxes of both heads above their necks aligned per axis."""
    std = smplx_head()
    cut = _neck_cut(robot_pts[:, 2], robot_pts[:, 1])
    rh = robot_pts[robot_pts[:, 2] >= cut]
    rlo, rhi = rh.min(0), rh.max(0)
    hlo, hhi = _to_robot_axes(std["box"][0]), _to_robot_axes(std["box"][1])
    lo, hi = np.minimum(hlo, hhi), np.maximum(hlo, hhi)
    k = (rhi - rlo) / np.maximum(hi - lo, 1e-9)
    return {n: rlo + k * (_to_robot_axes(p) - lo) for n, p in std["points"].items()}


def human_head_points(body: Any, names: tuple[str, ...] = HEAD_POINTS) -> np.ndarray:
    """``[T, len(names), 3]`` the standard head's points on a clip's human: rest offsets from the head joint,
    scaled by the subject's eye-to-head distance over the standard's, turned by the head's rotation."""
    std = smplx_head()
    hi = body.index("head")
    rest = np.asarray(body.rest_positions, dtype=np.float64)
    eyes = 0.5 * (rest[body.index("left_eye_smplhf")] + rest[body.index("right_eye_smplhf")])
    scale = float(np.linalg.norm(eyes - rest[hi])) / std["eye_dist"]
    off = np.stack([std["points"][n] - std["points"]["head"] for n in names]) * scale  # [P, 3]
    R = np.asarray(body.rotations)[:, hi]  # [T, 3, 3]
    return np.einsum("tij,pj->tpi", R, off) + np.asarray(body.positions)[:, hi, None]


def robot_head_landmarks(robot: str) -> dict[str, np.ndarray] | None:
    """The head points labelled in the robot's config (``head_landmarks.points``: name -> [3], torso frame at
    the zero pose, m), from the robot config or, for a humanoid with hands, its ``body`` config; None
    without labels. Labels are the general route: a head that is not a human head (G1: a cap and a ring
    around a sensor ball) has no face that the box fit can find."""
    import json

    from extreme_motion_retargeting.robots.humanoid import resolve_humanoid_config

    data = json.loads(resolve_humanoid_config(robot).read_text(encoding="utf-8"))
    lm = data.get("head_landmarks")
    if lm is None and data.get("body"):
        lm = json.loads(resolve_humanoid_config(data["body"]).read_text(encoding="utf-8")).get("head_landmarks")
    if not lm:
        return None
    return {k: np.asarray(v, dtype=np.float64) for k, v in lm["points"].items()}


__all__ = ["HEAD_POINTS", "fit_head_points", "human_head_points", "robot_head_landmarks", "smplx_head"]
