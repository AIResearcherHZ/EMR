"""Render retargeted humanoid motion to MP4 (the robot next to the human skeleton).

Reads ``<clip>.npz`` results of ``scripts/retarget/locomotion.py`` and draws the robot's visual meshes
(its real look, in the colours of the robot description) with EMR's software rasterizer
(:mod:`extreme_motion_retargeting.vis`), no OpenGL needed (optional ``eval`` extra for MuJoCo). ``--collision`` draws the evaluation geometry instead (convex
hulls of the collision geoms and of the visual meshes the evaluation adds; feet in orange). With
``--human`` the source skeleton (SOMA or SMPL-X), scaled to the robot like the retargeting targets, walks
beside it.

Usage::

    uv run --extra eval --extra vis python scripts/visualize/locomotion.py \\
        --result locomotion/g1/walk1_subject1.npz --start 300 --frames 150 --human \\
        --out locomotion/videos/g1_walk1.mp4
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", required=True, help="result .npz (relative to the outputs root unless absolute)")
    ap.add_argument("--out", required=True, help="output .mp4 (relative to the outputs root unless absolute)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--stride", type=int, default=1, help="render every n-th frame (video fps divided by n)")
    ap.add_argument("--human", action="store_true", help="draw the source skeleton beside the robot")
    ap.add_argument("--collision", action="store_true",
                    help="draw the evaluation geometry (convex hulls) instead of the visual meshes")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--body-models", default=None)
    args = ap.parse_args(argv)

    import torch

    torch.set_num_threads(1)
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult
    from extreme_motion_retargeting.vis.robot import RobotRenderer, human_skeleton
    from extreme_motion_retargeting.vis.video import write_mp4

    def out_path(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else paths.OUTPUTS_DIR / path

    res = LocomotionResult.load(out_path(args.result))
    sl = slice(args.start, min(res.num_frames, args.start + args.frames), args.stride)
    renderer = RobotRenderer(res.robot, args.width, args.height, view="collision" if args.collision else "visual")
    names = list(renderer.model.joint_names)
    order = [res.joint_names.index(n) for n in names]
    human = None
    if args.human:
        spec = importlib.util.spec_from_file_location("emr_scripts_eval_locomotion",
                                                      Path(__file__).resolve().parents[1] / "eval" / "locomotion.py")
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        load_human = evaluator.load_human

        motion = load_human(res.meta, {}, args.body_models)
        cp = res.meta["clip_params"]
        sk = human_skeleton(motion, cp["leg_scale"], cp["floor_dz"])
        human = {"points": sk["points"][sl], "parents": sk["parents"]}
    idx = range(res.num_frames)[sl]
    labels = [f"{res.robot}  {Path(args.result).stem}  frame {i}" for i in idx]
    frames = renderer.frames(res.root_pos[sl], res.root_quat[sl], res.dof_pos[sl][:, order], human=human,
                             labels=labels)
    path = write_mp4(out_path(args.out), frames, fps=res.fps / args.stride)
    print(f"wrote {paths.show_path(path)} ({len(idx)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
