"""Videos of retargeted humanoid motion (needs the optional ``eval`` extra for the robot geometry)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from extreme_motion_retargeting.array_cache import array_key, cached_arrays
from extreme_motion_retargeting.eval.robot_model import MjRobotModel, geom_points
from extreme_motion_retargeting.vis.render import Scene, draw_text, look_at

FOOT_COLOR, BODY_COLOR, HUMAN_COLOR = (0.85, 0.45, 0.2), (0.62, 0.66, 0.72), (0.2, 0.45, 0.85)
VIEWS, _MAX_VISUAL_FACES = ("visual", "collision"), 1500


def _hull_mesh(points: np.ndarray, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    pts = (
        points
        if np.all(radii == 0)
        else np.concatenate(
            [p + r * trimesh.creation.icosphere(subdivisions=2).vertices for p, r in zip(points, radii, strict=False)]
        )
    )
    hull = trimesh.convex.convex_hull(pts)
    return np.asarray(hull.vertices), np.asarray(hull.faces)


def _floor_grid(center: np.ndarray, half: float = 3.0, tile: float = 0.5) -> tuple[int, int, int]:
    return (
        int(np.floor((center[0] - half) / tile)),
        int(np.floor((center[1] - half) / tile)),
        int(round(2 * half / tile)),
    )


def _floor(center: np.ndarray, half: float = 3.0, tile: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i0, j0, n = _floor_grid(center, half, tile)
    ii, jj = np.meshgrid(np.arange(i0, i0 + n), np.arange(j0, j0 + n), indexing="ij")
    x, y, z = ii.ravel() * tile, jj.ravel() * tile, np.zeros(n * n)
    verts, k, c = (
        np.stack(
            [
                np.stack([x, y, z], -1),
                np.stack([x + tile, y, z], -1),
                np.stack([x + tile, y + tile, z], -1),
                np.stack([x, y + tile, z], -1),
            ],
            axis=1,
        ).reshape(-1, 3),
        4 * np.arange(len(x))[:, None],
        np.where(((ii + jj).ravel() % 2) != 0, 0.92, 0.8),
    )
    return (
        verts,
        np.hstack([k, k + 1, k + 2, k, k + 2, k + 3]).reshape(-1, 3),
        np.repeat(np.stack([c, c, c], -1), 4, axis=0),
    )


def _visual_mesh(m: Any, g: int) -> tuple[np.ndarray, np.ndarray]:
    import mujoco

    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(m.geom_dataid[g])
        va, vn, fa, fn = (
            int(m.mesh_vertadr[mid]),
            int(m.mesh_vertnum[mid]),
            int(m.mesh_faceadr[mid]),
            int(m.mesh_facenum[mid]),
        )
        return np.asarray(m.mesh_vert[va : va + vn], dtype=np.float64), np.asarray(m.mesh_face[fa : fa + fn])
    return _hull_mesh(*geom_points(m, g))


def _decimate_mesh(v: np.ndarray, f: np.ndarray, max_faces: int = _MAX_VISUAL_FACES) -> tuple[np.ndarray, np.ndarray]:
    if len(f) <= max_faces:
        return v, f

    def _build() -> dict[str, np.ndarray]:
        lo, span, lo_g, hi_g, best_v, best_f = (
            v.min(axis=0),
            float(np.maximum(v.max(axis=0) - v.min(axis=0), 1e-12).max()),
            6,
            128,
            v,
            f,
        )
        for _ in range(7):
            mid = (lo_g + hi_g) // 2
            _, inv = np.unique(np.floor((v - lo) * (mid / span)).astype(np.int64), axis=0, return_inverse=True)
            nf = inv[f]
            nf = nf[(nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])]
            nf = nf[np.sort(np.unique(np.sort(nf, axis=1), axis=0, return_index=True)[1])] if len(nf) else nf
            if len(nf) > max_faces:
                hi_g = mid - 1
            else:
                if len(nf) > 0:
                    nv = np.zeros((int(inv.max()) + 1, 3), dtype=np.float64)
                    np.add.at(nv, inv, v)
                    best_v, best_f = nv / np.maximum(np.bincount(inv)[:, None], 1), nf
                lo_g = mid + 1
        return {"v": best_v, "f": best_f}

    res = cached_arrays(
        "vis_decim",
        array_key("vis_decim_v1", int(max_faces), np.asarray(v, np.float32), np.asarray(f, np.int32)),
        _build,
    )
    return np.asarray(res["v"], dtype=np.float64), np.asarray(res["f"], dtype=np.int64)


class RobotRenderer:
    """Renders trajectories of one robot."""

    def __init__(
        self,
        model: MjRobotModel | str,
        width: int = 480,
        height: int = 360,
        device: str = "cpu",
        view: str = "visual",
        *,
        high_poly: bool = False,
        ssaa: int = 1,
    ) -> None:
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
        self.model = model if isinstance(model, MjRobotModel) else MjRobotModel(model)
        self.width, self.height, self.device, self.view, self.high_poly, self.ssaa = (
            width,
            height,
            device,
            view,
            bool(high_poly),
            int(ssaa),
        )
        m = self.model.model
        if view == "visual":
            self.geoms = [(g, *_visual_mesh(m, g)) for g in self.model.visual_geoms if m.geom_rgba[g, 3] > 0]
            self.colors = [tuple(float(c) for c in m.geom_rgba[g, :3]) for g, _, _ in self.geoms]
        else:
            self.geoms = [(g, *_hull_mesh(*geom_points(m, g))) for g in self.model.eval_geoms]
            self.colors = [
                FOOT_COLOR
                if g in self.model.foot_geom_set or m.geom_bodyid[g] in self.model.foot_body_ids
                else BODY_COLOR
                for g, _, _ in self.geoms
            ]
        if not self.geoms:
            raise ValueError(f"{self.model.config.name} has no {view} geoms to draw")
        self._draw_geoms = (
            [(g, *_decimate_mesh(v, f)) for g, v, f in self.geoms]
            if (view == "visual" and not self.high_poly)
            else self.geoms
        )

    def geom_vertices(self) -> list[np.ndarray]:
        return [
            self.model.data.geom_xpos[g] + v @ self.model.data.geom_xmat[g].reshape(3, 3).T for g, v, _ in self.geoms
        ]

    def _draw_vertices(self) -> list[np.ndarray]:
        return [
            self.model.data.geom_xpos[g] + v @ self.model.data.geom_xmat[g].reshape(3, 3).T
            for g, v, _ in self._draw_geoms
        ]

    def frames(
        self,
        root_pos: np.ndarray,
        root_quat_wxyz: np.ndarray,
        dof_pos: np.ndarray,
        human: dict[str, np.ndarray] | None = None,
        human_offset: Sequence[float] = (1.0, 0.0, 0.0),
        labels: Sequence[str] | None = None,
        view_dir: Sequence[float] = (0.0, 1.0, -0.3),
        distance: float = 4.2,
        ssaa: int | None = None,
    ) -> Iterator[np.ndarray]:
        """``[H, W, 3]`` uint8 images of a trajectory; ``human`` is ``{"points": [T, J, 3], "parents": [J]}`` (already
        scaled), drawn shifted by ``human_offset``.
        """
        view, off, aa = (
            np.asarray(view_dir, dtype=float),
            np.asarray(human_offset, dtype=float),
            (self.ssaa if ssaa is None else int(ssaa)),
        )
        view /= np.linalg.norm(view)
        scene, last_tile, base_meshes = None, None, 1 + len(self._draw_geoms)
        par = np.asarray(human["parents"]) if human is not None else None
        child = np.flatnonzero(par >= 0) if par is not None else None
        for t in range(len(dof_pos)):
            self.model.set_qpos(root_pos[t], root_quat_wxyz[t], dof_pos[t])
            rp = np.asarray(root_pos[t])
            tile_key, verts_list = _floor_grid(rp), self._draw_vertices()
            if scene is None:
                scene, last_tile = Scene(background=(1.0, 1.0, 1.0), device=self.device), tile_key
                fv, ff, fc = _floor(rp)
                scene.add_mesh(fv, ff, vertex_colors=fc, smooth=False)
                for (_, _, f), v, c in zip(self._draw_geoms, verts_list, self.colors, strict=True):
                    scene.add_mesh(v, f, color=c, smooth=False)
            else:
                if human is not None:
                    scene.truncate(base_meshes)
                if tile_key != last_tile:
                    fv, _, fc = _floor(rp)
                    scene.update_vertices(0, fv, vertex_colors=fc)
                    last_tile = tile_key
                for k, v in enumerate(verts_list, start=1):
                    scene.update_vertices(k, v)
            if human is not None and par is not None and child is not None:
                pts = human["points"][t] + off
                scene.add_segments(pts[par[child]], pts[child], radius=0.015, color=HUMAN_COLOR)
                scene.add_spheres(pts, 0.025, color=HUMAN_COLOR, subdivisions=1)
            target = np.array([rp[0], rp[1], 0.55 * max(rp[2], 0.3)]) + (0.5 * off if human is not None else 0.0)
            img = scene.render(
                look_at(target - distance * view, target, (0.0, 0.0, 1.0), 40.0, 0.05), self.width, self.height, ssaa=aa
            )
            yield draw_text(img, labels[t]) if labels is not None else img


def human_skeleton(
    motion: Any, scale: float, floor_dz: float = 0.0, joints: Sequence[str] | None = None
) -> dict[str, np.ndarray]:
    """Body joints of a :class:`~extreme_motion_retargeting.human.body.HumanMotion` scaled to the robot like the
    retargeting targets (positions times the leg scale, dropped by the floor offset; see
    :class:`~extreme_motion_retargeting.tasks.locomotion.engine.ClipParams`).
    """
    names = (
        list(joints)
        if joints is not None
        else (
            [
                n
                for n in motion.joint_names
                if n not in ("Jaw", "LeftEye", "RightEye")
                and not (n.startswith(("LeftHand", "RightHand")) and n not in ("LeftHand", "RightHand"))
            ]
            if motion.human_model == "soma"
            else list(motion.joint_names[:22])
        )
    )
    idx = motion.indices(names)
    lookup = {int(j): k for k, j in enumerate(idx)}

    def drawn_parent(j: int) -> int:
        p = int(motion.parents[j])
        while p >= 0 and p not in lookup:
            p = int(motion.parents[p])
        return lookup.get(p, -1)

    return {
        "points": motion.positions[:, idx] * scale - np.array([0.0, 0.0, floor_dz]),
        "parents": np.array([drawn_parent(int(j)) for j in idx]),
    }


__all__ = ["VIEWS", "RobotRenderer", "human_skeleton"]
