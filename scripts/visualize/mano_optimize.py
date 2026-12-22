"""Side-by-side before / after videos of ``scripts/optimize/mano.py`` results.

Example::

    uv run python scripts/visualize/mano_optimize.py outputs/mano_opt/grab/s1_mug_pass_1.npz

The object is see-through and the hand turns red where it is inside it. Pass both files of a two-hand clip together.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from emr.paths import OUTPUTS_DIR, resolve_repo_path, show_path

BACKGROUND, OBJECT = (0.97, 0.97, 0.98), (0.45, 0.60, 0.78, 0.45)
SKIN, INSIDE = np.array([0.90, 0.78, 0.68]), np.array([0.85, 0.05, 0.05])
RED_FROM_MM, RED_AT_MM = 1.0, 4.0


def _world(episode: Any, points: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mesh of an episode in the original world (a left hand's episode is mirrored)."""
    from emr.datasets.grab import MIRROR_X

    if episode.meta.get("mirrored") is None:
        return points, np.asarray(faces)
    return points @ MIRROR_X, np.ascontiguousarray(np.asarray(faces)[:, ::-1])


def _views(episodes: Sequence[Any], depth: Sequence[np.ndarray], fov: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Two camera paths ``(eye [T, 3], target [T, 3])`` that follow a hand, looking across the line from the object to
    the deepest hand points: one hand from two opposite sides, or each of two hands from the side of its deepest points.
    """
    from scipy.ndimage import uniform_filter1d

    from emr.datasets.bodies import object_bodies

    views = []
    for ep, d in zip(episodes, depth, strict=True):
        body = object_bodies(ep)[0]
        center = body.mesh.centroid @ np.swapaxes(body.poses[:, :3, :3], 1, 2) + body.poses[:, :3, 3]
        deep = np.take_along_axis(ep.hand.vertices, d.argmax(1)[:, None, None], 1)[:, 0]
        middle = ep.hand.vertices.mean(1)
        line, toward = (_world(ep, x, ep.hand.faces)[0].mean(0) for x in (deep - center, deep - middle))
        side = np.cross(line, [0.0, 0.0, 1.0])
        side /= max(np.linalg.norm(side), 1e-9)
        side = -side if side @ toward < 0.0 else side
        target = uniform_filter1d(_world(ep, middle, ep.hand.faces)[0], 15, axis=0, mode="nearest")
        reach = np.quantile(np.linalg.norm(ep.hand.vertices - middle[:, None], axis=-1), 0.98)
        for sign in (1.0, -1.0):
            v = sign * side + [0.0, 0.0, 0.5]
            views.append((target + reach / np.sin(np.radians(fov / 2)) * v / np.linalg.norm(v), target))
    return views if len(episodes) == 1 else views[::2]


def comparison_frames(
    before: Sequence[Any], after: Sequence[Any], title: str, width: int, height: int, fov: float, device: str
) -> Any:
    """Yield the video's frames: before | after, two views below each other (:func:`_views`)."""
    from emr.datasets.bodies import object_bodies
    from emr.tasks.mano_opt.scene import grid_distance, object_scene
    from emr.vis import Scene, compose_panels, draw_text, look_at

    scenes = [object_scene(object_bodies(e), e.hand.vertices, e.hand.fps) for e in before]
    depth = [
        [np.maximum(-1e3 * grid_distance(s, e.hand.vertices), 0.0) for s, e in zip(scenes, eps, strict=True)]
        for eps in (before, after)
    ]
    views = _views(before, depth[0], fov)
    for t in range(before[0].num_frames):
        columns = []
        for eps, depths in zip((before, after), depth, strict=True):
            scene = Scene(background=BACKGROUND, device=device)
            for ep, d in zip(eps, depths, strict=True):
                red = np.clip((d[t] - RED_FROM_MM) / (RED_AT_MM - RED_FROM_MM), 0.0, 1.0)[:, None]
                verts, faces = _world(ep, ep.hand.vertices[t], ep.hand.faces)
                scene.add_mesh(verts, faces, vertex_colors=(1.0 - red) * SKIN + red * INSIDE)
            for body in object_bodies(eps[0]):
                P = body.poses[t]
                verts = np.asarray(body.mesh.vertices) @ P[:3, :3].T + P[:3, 3]
                scene.add_mesh(*_world(eps[0], verts, body.mesh.faces), color=OBJECT, smooth=False)
            column = np.concatenate(
                [scene.render(look_at(eye[t], target[t], fov_y=fov), width, height) for eye, target in views]
            )
            deepest = max(float(d[t].max()) for d in depths)
            columns.append(draw_text(column, f"deepest point {deepest:.1f} mm", (10, 8), font_size=18))
        yield compose_panels(columns, titles=[f"{name}  |  {title}" for name in ("Before", "After")])


def render_comparison(
    before: Sequence[Any],
    after: Sequence[Any],
    path: Path,
    title: str,
    *,
    width: int = 560,
    height: int = 420,
    fov: float = 30.0,
    device: str = "cpu",
    max_frames: int | None = None,
) -> Path:
    """Write the before / after video of a clip (one episode per hand on each side)."""
    from emr.vis.video import write_mp4

    if max_frames is not None:
        before, after = ([e.select_frames(slice(max_frames)) for e in eps] for eps in (before, after))
    frames = comparison_frames(before, after, title, width, height, fov, device)
    partial_path = path.with_name(f".{path.stem}.partial.mp4")
    try:
        partial = write_mp4(partial_path, frames, fps=before[0].hand.fps)
        return partial.replace(path)
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    """Render the stored results of one clip to ``--out``."""
    from emr.tasks.mano_opt.clips import SIDES, load_clip, mirrored_form
    from emr.tasks.mano_opt.optimizer import with_motion
    from emr.tasks.mano_opt.result import ManoOptResult

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", type=Path, nargs="+", help="the .npz of one clip (one per hand)")
    p.add_argument("--root", type=Path, help="dataset root (default: the dataset's EMR_*_DIR or data folder)")
    p.add_argument("--mano-dir", type=Path, help="folder with MANO_RIGHT.pkl")
    p.add_argument("--out", type=Path, default=OUTPUTS_DIR / "videos" / "mano_opt.mp4", help="output .mp4")
    p.add_argument("--max-frames", type=int, help="only the first N frames")
    p.add_argument("--device", default="cpu", help="torch device of the renderer")
    args = p.parse_args(argv)
    results = sorted(
        (ManoOptResult.load(resolve_repo_path(r)) for r in args.results), key=lambda r: SIDES.index(r.side)
    )
    clip, options = results[0].report["clip"], results[0].report["options"]
    if any((r.report["clip"], r.report["options"]) != (clip, options) for r in results):
        p.error("the results are not from one clip")
    if clip["dataset"] == "generic":
        p.error("render your own clip with scripts/optimize/mano.py --render (the result does not hold its object)")
    sides = SIDES if options["bimanual"] else (results[0].side,)
    episodes = load_clip(
        clip["dataset"],
        clip["sequence"],
        sides,
        root=args.root,
        mano_dir=args.mano_dir,
        fps=options["fps"],
        crop=options["crop"],
    )
    before = [ep for ep, s in zip(episodes, sides, strict=True) if s in {r.side for r in results}]
    after = [with_motion(ep, mirrored_form(r, args.mano_dir)) for ep, r in zip(before, results, strict=True)]
    path = resolve_repo_path(args.out)
    render_comparison(before, after, path, clip["sequence"], max_frames=args.max_frames, device=args.device)
    print(show_path(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
