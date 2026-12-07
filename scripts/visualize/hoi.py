"""Render a stored HOI result: the human (left) and the robot (right) side by side, with the object
and the table, CPU rasterizer (:mod:`extreme_motion_retargeting.vis.render`, no OpenGL).

Human panel: the SMPL-X skeleton, both MANO hand meshes, the object (every part) and the table of
the input clip (reloaded from GRAB / ARCTIC). Robot panel: the robot's visual meshes
(:class:`extreme_motion_retargeting.vis.robot.RobotRenderer`; ``--collision`` the evaluation
geometry) with the object and the table where the result puts them. Each panel has a fixed camera
for the clip, looking at the middle of the pelvis and the object from the side.

Example::

    uv run python scripts/visualize/hoi.py --result hoi/hand_first/s1_cup_drink_1.npz \\
        --out hoi/videos/hand_first_s1_cup_drink_1.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

OBJECT_COLOR = (0.85, 0.55, 0.25)
TABLE_COLOR = (0.75, 0.68, 0.58)
HAND_COLOR = (0.93, 0.76, 0.66)
HUMAN_COLOR = (0.2, 0.45, 0.85)


def camera_for(pelvis: np.ndarray, obj: np.ndarray, distance: float):
    from extreme_motion_retargeting.vis.render import look_at

    f = obj[:2] - pelvis[:2]
    f = f / max(np.linalg.norm(f), 1e-6)
    f3 = np.array([f[0], f[1], 0.0])
    n = np.cross([0.0, 0.0, 1.0], f3)
    target = 0.5 * (pelvis + obj)
    target[2] = 0.5 * (pelvis[2] + obj[2])
    d = -0.35 * f3 + 0.95 * n + np.array([0.0, 0.0, 0.35])
    d /= np.linalg.norm(d)
    return look_at(target + distance * d, target, (0.0, 0.0, 1.0), 40.0, 0.05)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", required=True, help="result .npz / .json (relative to the outputs root)")
    ap.add_argument("--out", default=None, help="output .mp4 (relative to the outputs root; default "
                                                "hoi/videos/<method>_<clip>.mp4)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=400)
    ap.add_argument("--distance", type=float, default=2.8)
    ap.add_argument("--collision", action="store_true", help="draw the robot's evaluation geometry")
    ap.add_argument("--still", type=int, default=None, help="also save this rendered frame as <out>.png")
    args = ap.parse_args(argv)

    import torch

    torch.set_num_threads(1)
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.tasks.hoi import HOIResult
    from extreme_motion_retargeting.vis.render import Scene, compose_panels
    from extreme_motion_retargeting.vis.robot import RobotRenderer, _floor
    from extreme_motion_retargeting.vis.video import write_mp4

    def out_path(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else paths.OUTPUTS_DIR / path

    res = HOIResult.load(out_path(args.result))
    clip = load_hoi_clip(res.meta.get("input", {}).get("clip_id") or res.clip, max_frames=res.meta.get("max_frames"))
    renderer = RobotRenderer(res.robot, args.width, args.height, view="collision" if args.collision else "visual")
    names = list(renderer.model.joint_names)
    dof = res.joints(names)
    stop = res.num_frames if args.frames is None else min(res.num_frames, args.start + args.frames)
    idx = list(range(args.start, stop, args.stride))
    tab_v = clip.table_vertices
    body = clip.body
    sk = body.indices(list(body.joint_names[:22]))
    par = body.parents[sk]
    lookup = {int(j): k for k, j in enumerate(sk)}
    par = np.array([lookup.get(int(p), -1) for p in par])
    child = np.flatnonzero(par >= 0)
    fr = res.frames
    h_cam = camera_for(body.positions[fr, body.index("pelvis")].mean(0), clip.object_poses[fr, :3, 3].mean(0),
                       args.distance)
    r_cam = camera_for(res.q[:, :3].mean(0), res.object_poses[:, :3, 3].mean(0), args.distance * 0.8)

    def add_rigid(scene, verts, faces, T, scale, color):
        scene.add_mesh((scale * verts) @ T[:3, :3].T + T[:3, 3], faces, color=color, smooth=False)

    frames = []
    for t in idx:
        ft = int(fr[t])
        hs = Scene(background=(1.0, 1.0, 1.0))
        fv, ff, fc = _floor(body.positions[ft, 0])
        hs.add_mesh(fv, ff, vertex_colors=fc, smooth=False)
        pts = body.positions[ft, sk]
        hs.add_segments(pts[par[child]], pts[child], radius=0.012, color=HUMAN_COLOR)
        hs.add_spheres(pts, 0.02, color=HUMAN_COLOR, subdivisions=1)
        for side in ("right", "left"):
            h = clip.hands[side]
            hs.add_mesh(h.vertices[ft], np.ascontiguousarray(h.faces), color=HAND_COLOR)
        for part in clip.parts:
            add_rigid(hs, part.vertices, part.faces, part.poses[ft], 1.0, OBJECT_COLOR)
        if tab_v is not None:
            add_rigid(hs, tab_v, clip.table_faces, clip.table_poses[ft], 1.0, TABLE_COLOR)
        h_img = hs.render(h_cam, args.width, args.height)
        renderer.model.set_qpos(res.q[t, :3], res.q[t, 3:7], dof[t])
        rs = Scene(background=(1.0, 1.0, 1.0))
        fv, ff, fc = _floor(res.q[t, :3])
        rs.add_mesh(fv, ff, vertex_colors=fc, smooth=False)
        for (_, _, f), v, c in zip(renderer.geoms, renderer.geom_vertices(), renderer.colors, strict=True):
            rs.add_mesh(v, f, color=c, smooth=False)
        parts_t = res.part_poses[t] if len(res.part_names) == len(clip.parts) else \
            res.parts_like(res.object_poses[t:t + 1], clip, res.frames[t:t + 1])[0]
        for part, Tp in zip(clip.parts, parts_t, strict=False):
            add_rigid(rs, part.vertices, part.faces, Tp, res.object_scale, OBJECT_COLOR)
        if tab_v is not None and res.table_poses is not None:
            add_rigid(rs, tab_v, clip.table_faces, res.table_poses[t], res.table_scale, TABLE_COLOR)
        r_img = rs.render(r_cam, args.width, args.height)
        frames.append(compose_panels([h_img, r_img], [f"human ({str(clip.meta.get('dataset', '')).upper()})  {res.clip}  frame {t}",
                                                      f"{res.robot}  ({res.method})"]))
    out = out_path(args.out or f"hoi/videos/{res.method}_{res.clip}.mp4")
    path = write_mp4(out, frames, fps=res.fps / args.stride)
    if args.still is not None:
        from PIL import Image

        Image.fromarray(frames[min(args.still, len(frames) - 1)]).save(out.with_suffix(".png"))
    print(f"wrote {paths.show_path(path)} ({len(idx)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
