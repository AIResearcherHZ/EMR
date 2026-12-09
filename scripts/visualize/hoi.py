"""Render a stored HOI result side-by-side (human vs robot)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

OBJECT_COLOR, TABLE_COLOR, HAND_COLOR, HUMAN_COLOR = (
    (0.85, 0.55, 0.25),
    (0.75, 0.68, 0.58),
    (0.93, 0.76, 0.66),
    (0.2, 0.45, 0.85),
)


def camera_for(pelvis, obj, distance: float):
    import numpy as np
    from extreme_motion_retargeting.vis.render import look_at

    f = obj[:2] - pelvis[:2]
    f = f / max(np.linalg.norm(f), 1e-6)
    f3 = np.array([f[0], f[1], 0.0])
    target, d = 0.5 * (pelvis + obj), -0.35 * f3 + 0.95 * np.cross([0.0, 0.0, 1.0], f3) + np.array([0.0, 0.0, 0.35])
    return look_at(target + distance * (d / np.linalg.norm(d)), target, (0.0, 0.0, 1.0), 40.0, 0.05)


def skeleton22(body):
    """Body joint indices of the first 22 SMPL-X joints, their parents in that list and the joints that have one."""
    import numpy as np

    sk = body.indices(list(body.joint_names[:22]))
    lookup = {int(j): k for k, j in enumerate(sk)}
    par = np.array([lookup.get(int(p), -1) for p in body.parents[sk]])
    return sk, par, np.flatnonzero(par >= 0)


def add_rigid(sc, v, f, T, s: float, c) -> None:
    """Add mesh ``(v, f)`` scaled by ``s`` and placed by ``T`` to scene ``sc``."""
    sc.add_mesh((s * v) @ T[:3, :3].T + T[:3, 3], f, color=c, smooth=False)


def build_hoi_human_scene(clip, ft: int, sk, par, child):
    """Scene of the human at frame ``ft``: floor, skeleton, hand meshes, the object parts and the table."""
    import numpy as np
    from extreme_motion_retargeting.vis.render import Scene
    from extreme_motion_retargeting.vis.robot import _floor

    hs = Scene(background=(1.0, 1.0, 1.0))
    fv, ff, fc = _floor(clip.body.positions[ft, 0])
    hs.add_mesh(fv, ff, vertex_colors=fc, smooth=False)
    pts = clip.body.positions[ft, sk]
    hs.add_segments(pts[par[child]], pts[child], radius=0.012, color=HUMAN_COLOR)
    hs.add_spheres(pts, 0.02, color=HUMAN_COLOR, subdivisions=1)
    for side in ("right", "left"):
        h = clip.hands[side]
        hs.add_mesh(h.vertices[ft], np.ascontiguousarray(h.faces), color=HAND_COLOR)
    for part in clip.parts:
        add_rigid(hs, part.vertices, part.faces, part.poses[ft], 1.0, OBJECT_COLOR)
    if clip.table_vertices is not None:
        add_rigid(hs, clip.table_vertices, clip.table_faces, clip.table_poses[ft], 1.0, TABLE_COLOR)
    return hs


def build_hoi_robot_scene(clip, res, rend, dof_t, t: int, obj_color=OBJECT_COLOR):
    """Scene of the robot at frame ``t`` of result ``res``: floor, robot meshes and the object."""
    from extreme_motion_retargeting.vis.render import Scene
    from extreme_motion_retargeting.vis.robot import _floor

    rend.model.set_qpos(res.q[t, :3], res.q[t, 3:7], dof_t)
    rs = Scene(background=(1.0, 1.0, 1.0))
    fv, ff, fc = _floor(res.q[t, :3])
    rs.add_mesh(fv, ff, vertex_colors=fc, smooth=False)
    for (_, _, f), v, c in zip(rend.geoms, rend.geom_vertices(), rend.colors, strict=True):
        rs.add_mesh(v, f, color=c, smooth=False)
    parts_t = (
        res.part_poses[t]
        if len(res.part_names) == len(clip.parts)
        else res.parts_like(res.object_poses[t : t + 1], clip, res.frames[t : t + 1])[0]
    )
    for part, Tp in zip(clip.parts, parts_t, strict=False):
        add_rigid(rs, part.vertices, part.faces, Tp, res.object_scale, obj_color)
    if clip.table_vertices is not None and res.table_poses is not None:
        add_rigid(rs, clip.table_vertices, clip.table_faces, res.table_poses[t], res.table_scale, TABLE_COLOR)
    return rs, parts_t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--result", dict(required=True, help="result .npz / .json (relative to the outputs root)")),
        (
            "--out",
            dict(
                default=None, help="output .mp4 (relative to the outputs root; default hoi/videos/<method>_<clip>.mp4)"
            ),
        ),
        ("--start", dict(type=int, default=0)),
        ("--frames", dict(type=int, default=None)),
        ("--stride", dict(type=int, default=1, help="render every n-th frame (video fps divided by n)")),
        ("--width", dict(type=int, default=480, help="panel width in pixels")),
        ("--height", dict(type=int, default=400, help="panel height in pixels")),
        ("--distance", dict(type=float, default=2.8, help="whole-body camera distance (m)")),
        ("--collision", dict(action="store_true", help="draw the robot's evaluation geometry")),
        ("--still", dict(type=int, default=None, help="also save this rendered frame as <out>.png")),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args(argv)
    import torch
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.tasks.hoi import HOIResult
    from extreme_motion_retargeting.vis.render import compose_panels
    from extreme_motion_retargeting.vis.robot import RobotRenderer
    from extreme_motion_retargeting.vis.video import write_mp4

    def out_path(p: str) -> Path:
        return Path(p) if Path(p).is_absolute() else paths.OUTPUTS_DIR / p

    torch.set_num_threads(1)
    res = HOIResult.load(out_path(args.result))
    clip = load_hoi_clip(res.meta.get("input", {}).get("clip_id") or res.clip, max_frames=res.meta.get("max_frames"))
    renderer = RobotRenderer(res.robot, args.width, args.height, view="collision" if args.collision else "visual")
    dof = res.joints(list(renderer.model.joint_names))
    idx = list(
        range(
            args.start,
            res.num_frames if args.frames is None else min(res.num_frames, args.start + args.frames),
            args.stride,
        )
    )
    sk, par, child = skeleton22(clip.body)
    h_cam = camera_for(
        clip.body.positions[res.frames, clip.body.index("pelvis")].mean(0),
        clip.object_poses[res.frames, :3, 3].mean(0),
        args.distance,
    )
    r_cam = camera_for(res.q[:, :3].mean(0), res.object_poses[:, :3, 3].mean(0), args.distance * 0.8)
    frames = [
        compose_panels(
            [
                build_hoi_human_scene(clip, int(res.frames[t]), sk, par, child).render(h_cam, args.width, args.height),
                build_hoi_robot_scene(clip, res, renderer, dof[t], t)[0].render(r_cam, args.width, args.height),
            ],
            [
                f"human ({str(clip.meta.get('dataset', '')).upper()})  {res.clip}  frame {t}",
                f"{res.robot}  ({res.method})",
            ],
        )
        for t in idx
    ]
    out = out_path(args.out or f"hoi/videos/{res.method}_{res.clip}.mp4")
    path = write_mp4(out, frames, fps=res.fps / args.stride)
    if args.still is not None:
        from PIL import Image

        Image.fromarray(frames[min(args.still, len(frames) - 1)]).save(out.with_suffix(".png"))
    print(f"wrote {paths.show_path(path)} ({len(idx)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
