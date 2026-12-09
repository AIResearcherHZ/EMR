"""Render retargeted humanoid motion to MP4."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Render one result (optionally beside the source skeleton) to MP4."""
    ap = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--result", dict(required=True, help="result .npz (relative to the outputs root unless absolute)")),
        ("--out", dict(required=True, help="output .mp4 (relative to the outputs root unless absolute)")),
        ("--start", dict(type=int, default=0)),
        ("--frames", dict(type=int, default=150)),
        ("--stride", dict(type=int, default=1, help="render every n-th frame (video fps divided by n)")),
        ("--human", dict(action="store_true", help="draw the source skeleton beside the robot")),
        (
            "--collision",
            dict(action="store_true", help="draw the evaluation geometry (convex hulls) instead of the visual meshes"),
        ),
        ("--width", dict(type=int, default=480, help="panel width in pixels")),
        ("--height", dict(type=int, default=360, help="panel height in pixels")),
        ("--body-models", dict(default=None)),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args(argv)
    import torch
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult
    from extreme_motion_retargeting.vis.robot import RobotRenderer, human_skeleton
    from extreme_motion_retargeting.vis.video import write_mp4

    out_path = lambda p: Path(p) if Path(p).is_absolute() else paths.OUTPUTS_DIR / p  # noqa: E731
    torch.set_num_threads(1)
    res = LocomotionResult.load(out_path(args.result))
    sl = slice(args.start, min(res.num_frames, args.start + args.frames), args.stride)
    renderer = RobotRenderer(res.robot, args.width, args.height, view="collision" if args.collision else "visual")
    order, human = [res.joint_names.index(n) for n in renderer.model.joint_names], None
    if args.human:
        spec = importlib.util.spec_from_file_location(
            "emr_scripts_eval_locomotion", Path(__file__).resolve().parents[1] / "eval" / "locomotion.py"
        )
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        cp = res.meta["clip_params"]
        sk = human_skeleton(evaluator.load_human(res.meta, {}, args.body_models), cp["leg_scale"], cp["floor_dz"])
        human = {"points": sk["points"][sl], "parents": sk["parents"]}
    idx = range(res.num_frames)[sl]
    path = write_mp4(
        out_path(args.out),
        renderer.frames(
            res.root_pos[sl],
            res.root_quat[sl],
            res.dof_pos[sl][:, order],
            human=human,
            labels=[f"{res.robot}  {Path(args.result).stem}  frame {i}" for i in idx],
        ),
        fps=res.fps / args.stride,
    )
    print(f"wrote {paths.show_path(path)} ({len(idx)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
