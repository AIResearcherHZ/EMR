"""Videos of retargeted humanoid motion (needs the optional ``eval`` extra for the robot geometry).

The robot is drawn from its MuJoCo evaluation model (:mod:`extreme_motion_retargeting.eval.robot_model`)
with the CPU rasterizer of :mod:`extreme_motion_retargeting.vis.render` (no OpenGL), on a checkered
floor at z = 0, optionally next to the human source skeleton (shifted sideways and scaled to the
robot). Two views: ``"visual"`` (default) draws the visual meshes of the robot description, the
robot's real look, in their own colours; ``"collision"`` draws the evaluation geometry, every
geom as its convex hull (what the evaluation scores: collision geoms plus the visual meshes the
evaluation adds; spheres, capsules and boxes as meshes; feet in orange). The camera follows the
root at a fixed distance.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from extreme_motion_retargeting.eval.robot_model import MjRobotModel, geom_points
from extreme_motion_retargeting.vis.render import Scene, look_at

FOOT_COLOR = (0.85, 0.45, 0.2)
BODY_COLOR = (0.62, 0.66, 0.72)
HUMAN_COLOR = (0.2, 0.45, 0.85)


def _hull_mesh(points: np.ndarray, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangle mesh (geom frame) of a geom given by points (+ radii: spheres around them)."""
    import trimesh

    if np.all(radii == 0):
        hull = trimesh.convex.convex_hull(points)
    else:
        ball = trimesh.creation.icosphere(subdivisions=2)
        pts = np.concatenate([p + r * ball.vertices for p, r in zip(points, radii, strict=False)])
        hull = trimesh.convex.convex_hull(pts)
    return np.asarray(hull.vertices), np.asarray(hull.faces)


def _floor(center: np.ndarray, half: float = 3.0, tile: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Checkered floor quads around ``center`` (xy), z = 0. Tiles are coloured by their world grid
    index, so the pattern stays fixed in the world while the patch follows the camera."""
    verts, faces, colors = [], [], []
    i0 = int(np.floor((center[0] - half) / tile))
    j0 = int(np.floor((center[1] - half) / tile))
    n = int(round(2 * half / tile))
    for i in range(i0, i0 + n):
        for j in range(j0, j0 + n):
            x, y = i * tile, j * tile
            k = len(verts)
            verts += [(x, y, 0.0), (x + tile, y, 0.0), (x + tile, y + tile, 0.0), (x, y + tile, 0.0)]
            faces += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
            c = 0.92 if (i + j) % 2 else 0.8
            colors += [(c, c, c)] * 4
    return np.array(verts), np.array(faces), np.array(colors)


VIEWS: tuple[str, ...] = ("visual", "collision")


def _visual_mesh(m: Any, g: int) -> tuple[np.ndarray, np.ndarray]:
    """Triangle mesh (geom frame) of a visual geom: a mesh geom's own triangles, other types as hulls."""
    import mujoco

    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(m.geom_dataid[g])
        va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        return np.asarray(m.mesh_vert[va:va + vn], dtype=np.float64), np.asarray(m.mesh_face[fa:fa + fn])
    return _hull_mesh(*geom_points(m, g))


class RobotRenderer:
    """Renders trajectories of one robot.

    Args:
        model: the robot's MuJoCo evaluation model (or a robot config name).
        width, height: image size.
        device: torch device of the rasterizer (default CPU).
        view: ``"visual"`` (visual meshes, model colours) or ``"collision"`` (evaluation geometry
            as convex hulls), see the module docstring.
    """

    def __init__(self, model: MjRobotModel | str, width: int = 480, height: int = 360, device: str = "cpu",
                 view: str = "visual") -> None:
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
        self.model = model if isinstance(model, MjRobotModel) else MjRobotModel(model)
        self.width, self.height, self.device, self.view = width, height, device, view
        m = self.model.model
        self.geoms: list[tuple[int, np.ndarray, np.ndarray]] = []
        if view == "visual":
            for g in self.model.visual_geoms:
                if m.geom_rgba[g, 3] <= 0:
                    continue
                v, f = _visual_mesh(m, g)
                self.geoms.append((g, v, f))
            self.colors = [tuple(float(c) for c in m.geom_rgba[g, :3]) for g, _, _ in self.geoms]
        else:
            foot = self.model.foot_geom_set
            for g in self.model.eval_geoms:
                v, f = _hull_mesh(*geom_points(m, g))
                self.geoms.append((g, v, f))
            self.colors = [FOOT_COLOR if g in foot or m.geom_bodyid[g] in self.model.foot_body_ids else BODY_COLOR
                           for g, _, _ in self.geoms]
        if not self.geoms:
            raise ValueError(f"{self.model.config.name} has no {view} geoms to draw")

    def geom_vertices(self) -> list[np.ndarray]:
        d = self.model.data
        return [d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T for g, v, _ in self.geoms]

    def frames(self, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, dof_pos: np.ndarray,
               human: dict[str, np.ndarray] | None = None, human_offset: Sequence[float] = (1.0, 0.0, 0.0),
               labels: Sequence[str] | None = None, view_dir: Sequence[float] = (0.0, 1.0, -0.3),
               distance: float = 4.2) -> Iterator[np.ndarray]:
        """``[H, W, 3]`` uint8 images of a trajectory; ``human`` is ``{"points": [T, J, 3],
        "parents": [J]}`` (already scaled), drawn shifted by ``human_offset``."""
        from extreme_motion_retargeting.vis.render import draw_text

        view = np.asarray(view_dir, dtype=float)
        view /= np.linalg.norm(view)
        off = np.asarray(human_offset, dtype=float)
        for t in range(len(dof_pos)):
            self.model.set_qpos(root_pos[t], root_quat_wxyz[t], dof_pos[t])
            scene = Scene(background=(1.0, 1.0, 1.0), device=self.device)
            fv, ff, fc = _floor(np.asarray(root_pos[t]))
            scene.add_mesh(fv, ff, vertex_colors=fc, smooth=False)
            for (_, _, f), v, c in zip(self.geoms, self.geom_vertices(), self.colors, strict=True):
                scene.add_mesh(v, f, color=c, smooth=False)
            if human is not None:
                pts = human["points"][t] + off
                par = np.asarray(human["parents"])
                child = np.flatnonzero(par >= 0)
                scene.add_segments(pts[par[child]], pts[child], radius=0.015, color=HUMAN_COLOR)
                scene.add_spheres(pts, 0.025, color=HUMAN_COLOR, subdivisions=1)
            target = np.array([root_pos[t][0], root_pos[t][1], 0.55 * max(root_pos[t][2], 0.3)])
            if human is not None:
                target = target + 0.5 * off
            cam = look_at(target - distance * view, target, (0.0, 0.0, 1.0), 40.0, 0.05)
            img = scene.render(cam, self.width, self.height)
            if labels is not None:
                img = draw_text(img, labels[t])
            yield img


def human_skeleton(motion: Any, scale: float, floor_dz: float = 0.0,
                   joints: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    """Body joints of a :class:`~extreme_motion_retargeting.human.body.HumanMotion` scaled to the
    robot like the retargeting targets (positions times the leg scale, dropped by the floor offset;
    see :class:`~extreme_motion_retargeting.tasks.locomotion.engine.ClipParams`)."""
    if joints is not None:
        names = list(joints)
    elif motion.human_model == "soma":
        # SOMA orders the left fingers before the right arm and the legs last: take the body joints
        # (no fingers, jaw or eyes) by name instead of the first 22 (SMPL-X's body joints).
        names = [n for n in motion.joint_names if n not in ("Jaw", "LeftEye", "RightEye")
                 and not (n.startswith(("LeftHand", "RightHand")) and n not in ("LeftHand", "RightHand"))]
    else:
        names = list(motion.joint_names[:22])
    idx = motion.indices(names)
    pos = motion.positions[:, idx] * scale - np.array([0.0, 0.0, floor_dz])
    lookup = {int(j): k for k, j in enumerate(idx)}

    def drawn_parent(j: int) -> int:  # nearest ancestor that is drawn (skipped joints are bridged)
        p = int(motion.parents[j])
        while p >= 0 and p not in lookup:
            p = int(motion.parents[p])
        return lookup.get(p, -1)

    parents = np.array([drawn_parent(int(j)) for j in idx])
    return {"points": pos, "parents": parents}


__all__ = ["VIEWS", "RobotRenderer", "human_skeleton"]
