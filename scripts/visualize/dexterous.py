"""Render stored dexterous hand retargeting runs as side-by-side MP4s."""

from __future__ import annotations

import argparse
import colorsys
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from extreme_motion_retargeting._platform import ffmpeg_concat_entry
from extreme_motion_retargeting.paths import OUTPUTS_DIR, REPO_ROOT, resolve_repo_path, show_path

LABELS = {
    "contact_frax": "Hand mesh only",
    "contact_surface": "Hand mesh + Object mesh",
    "contact_surface_strict": "Hand mesh + Object mesh (strict)",
    "interaction_mesh": "Keypoints + Object mesh",
}
SKIN, CONTACT, OBJECT, ROBOT, PAD, BACKGROUND = (
    (0.93, 0.78, 0.66),
    (0.86, 0.22, 0.22),
    (0.62, 0.78, 0.62),
    (0.72, 0.74, 0.78),
    (0.40, 0.58, 0.86),
    (0.97, 0.97, 0.97),
)
COMMON_CLI = (
    ("--grab-root", dict(default=None, help="GRAB root (default $EMR_GRAB_DIR or <data>/raw_datasets/dexterous/grab)")),
    ("--arctic-root", dict(default=None, help="ARCTIC root for runs of --dataset arctic (default $EMR_ARCTIC_DIR)")),
    (
        "--oakink2-root",
        dict(default=None, help="OakInk2 root for runs of --dataset oakink2 (default $EMR_OAKINK2_DIR)"),
    ),
    (
        "--oakink2-manifest",
        dict(
            default="extreme_motion_retargeting/configs/datasets/oakink2_sub48.json",
            help="OakInk2 manifest the runs used (repository-relative)",
        ),
    ),
    ("--mano-dir", dict(default=None, help="MANO directory (default $EMR_MANO_DIR or <data>/body_models)")),
    ("--jobs", dict(type=int, default=1, help="clips rendered in parallel")),
    ("--threads", dict(type=int, default=1, help="torch threads per job")),
    ("--device", dict(default="cpu", help="render device")),
    ("--fov", dict(type=float, default=35.0, help="vertical field of view in degrees")),
    ("--speed", dict(type=float, default=1.0, help="playback speed factor")),
    (
        "--max-frames",
        dict(
            type=int,
            default=None,
            help="render only the first frames (a run made with --max-frames is rendered on its own frames)",
        ),
    ),
    ("--concat", dict(default=None, help="file name (in --out-dir) of the concatenated video")),
)


def region_color(k: int) -> tuple[float, float, float]:
    """Distinct color per human region (golden-ratio HSV wheel)."""
    return colorsys.hsv_to_rgb((k * 0.61803398875) % 1.0, 0.75, 0.95)


def resolve_dir(path: str | Path) -> Path:
    """A run or output folder: as given when absolute; relative to the repository when its first folder exists there
    (``outputs/grab_to_robot_hand/grab_runs``, the meaning before 0.1.9); else relative to the outputs root
    (``grab_to_robot_hand/grab_runs``, as ``scripts/retarget/dexterous.py`` prints it when the outputs root is outside
    the repository).
    """
    path = Path(path)
    return (
        path
        if path.is_absolute()
        else ((REPO_ROOT / path) if (not path.parts or (REPO_ROOT / path.parts[0]).exists()) else (OUTPUTS_DIR / path))
    )


def check_run_dir(parser: argparse.ArgumentParser, spec: str) -> Path:
    """``--run-dir`` resolved by :func:`resolve_dir`; a missing folder is a usage error (exit 2)."""
    run_dir = resolve_dir(spec)
    if not run_dir.is_dir():
        parser.error(f"--run-dir {spec}: no such folder in the repository or the outputs root (EMR_OUTPUTS_DIR)")
    return run_dir


def load_stored(path: Path, methods: list[str]):
    """Trajectories, anchors and per-frame established-anchor counts of a stored run."""
    import numpy as np
    from extreme_motion_retargeting.contact.anchors import ContactAnchors

    with np.load(path) as data:
        keys = {m: f"q_{m}" if f"q_{m}" in data.files else None for m in methods}
        if missing := [m for m, k in keys.items() if k is None]:
            raise KeyError(f"{path.name} stores no trajectory of {missing}")
        q, anchors = {m: np.asarray(data[k]) for m, k in keys.items()}, ContactAnchors.from_npz_dict(data, "anchors_")
        counts = {
            m: np.bincount(
                data[f"metrics_{k[2:]}_records_frame"][data[f"metrics_{k[2:]}_records_established"].astype(bool)],
                minlength=anchors.num_frames,
            )
            for m, k in keys.items()
            if f"metrics_{k[2:]}_records_frame" in data and f"metrics_{k[2:]}_records_established" in data
        }
    return q, anchors, counts


def robot_link_meshes(robot):
    """``(link index, vertices in the link frame, faces, is_pad)`` of every visual mesh (``is_pad`` marks the fingertip
    elastomers, the tactile pads, drawn in a second color).
    """
    import numpy as np
    import trimesh

    tactile_links = {c for link, comps in robot.config.pad_geometry.items() for c in comps if c != link}
    out = []
    for link, specs in robot.kinematics.visual.items():
        if specs:
            parts = [s.load() for s in specs]
            mesh = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
            out.append(
                (
                    robot.link_index[link],
                    np.asarray(mesh.vertices),
                    np.asarray(mesh.faces),
                    ("elastomer" in link) or (link in tactile_links),
                )
            )
    return out


def run_robot(settings: dict) -> str:
    """The robot hand of a stored run: ``settings["robot"]`` when the run recorded it, else the robot of its task config
    (``settings["task_config"]``, repository-relative; runs of ``scripts/retarget/dexterous.py`` record only that), else
    SHARPA Wave (old runs).
    """
    if settings.get("robot"):
        return str(settings["robot"])
    if settings.get("task_config"):
        from extreme_motion_retargeting.tasks.dexterous.config import load_task_config

        return load_task_config(resolve_repo_path(settings["task_config"])).robot
    return "sharpa_wave"


def smooth(x, window: int):
    """Centered moving average along axis 0 (edge-padded), for a steady camera."""
    import numpy as np

    if window <= 1 or len(x) < 2:
        return x
    pad, kernel = window // 2, np.ones(window) / window
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)])
    return np.stack([np.convolve(xp[:, j], kernel, mode="valid")[: len(x)] for j in range(x.shape[1])], axis=1)


def load_episode(
    dataset: str, seq: str, st: dict, args: argparse.Namespace, side: str = "right", contact_hands: str | None = None
):
    """The source episode of clip ``seq`` (GRAB, ARCTIC or OakInk2) with the run's settings ``st``."""
    fps, pad_s, crop = st.get("fps", 30.0), st.get("contact_pad_s", 0.5), st.get("crop", "contact")
    if dataset == "oakink2":
        from extreme_motion_retargeting.datasets.oakink2 import load_oakink2_clip, read_oakink2_manifest

        entry = {c["id"]: c for c in read_oakink2_manifest(resolve_repo_path(args.oakink2_manifest))}[seq]
        return load_oakink2_clip(entry, args.oakink2_root, mano_dir=args.mano_dir, fps=fps, pad_s=pad_s, side=side)
    if dataset == "arctic":
        from extreme_motion_retargeting.datasets.arctic import load_arctic_sequence

        return load_arctic_sequence(
            seq,
            args.arctic_root,
            mano_dir=args.mano_dir,
            fps=fps,
            crop=crop,
            contact_pad_s=pad_s,
            side=side,
            contact_hands=contact_hands,
        )
    from extreme_motion_retargeting.datasets.grab import load_grab_sequence, resolve_grab_root

    return load_grab_sequence(
        seq,
        resolve_grab_root(args.grab_root),
        mano_dir=args.mano_dir,
        fps=fps,
        crop=crop,
        contact_pad_s=pad_s,
        hand_template=st.get("hand_template", "subject"),
        side=side,
        contact_hands=contact_hands,
    )


def render_clip(label: str, args: argparse.Namespace) -> tuple[str, float, str]:
    """Render one clip in this (worker) process; returns ``(label, seconds, mp4 path or error)``."""
    t0 = time.perf_counter()
    try:
        path = _render(label, args)
    except Exception as exc:
        return label, time.perf_counter() - t0, f"ERROR {type(exc).__name__}: {exc}"
    return label, time.perf_counter() - t0, show_path(path)


def _render(label: str, args: argparse.Namespace) -> Path:
    import numpy as np
    import torch
    from extreme_motion_retargeting.contact.sources import ProximityContact, proximity_contact
    from extreme_motion_retargeting.datasets.bodies import object_bodies
    from extreme_motion_retargeting.eval.bench import cut_clip
    from extreme_motion_retargeting.human.regions import REGIONS
    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.vis import Scene, compose_panels, draw_text, look_at
    from extreme_motion_retargeting.vis.video import write_mp4

    torch.set_num_threads(args.threads)
    run_dir = resolve_dir(args.run_dir)
    row = json.loads((run_dir / f"{label}.json").read_text(encoding="utf-8"))
    st, methods = row.get("settings", {}), list(args.methods)
    seq, dataset = row.get("sequence") or label.replace("_", "/", 1) + ".npz", st.get("dataset", "grab")
    episode = load_episode(
        dataset,
        row["sequence"] if dataset in ("oakink2", "arctic") else seq,
        st,
        args,
        side=row.get("side", "right") if dataset == "oakink2" else "right",
        contact_hands=st.get("contact_hands"),
    )
    q, anchors, counts = load_stored(run_dir / f"{label}.npz", methods)
    if (run_max := st.get("max_frames")) is not None and int(run_max) < episode.num_frames:
        episode, _ = cut_clip(episode, anchors, slice(0, int(run_max)))
    if anchors.num_frames != episode.num_frames:
        raise ValueError(f"stored run has {anchors.num_frames} frames, the episode {episode.num_frames}")
    bodies, titles = (
        object_bodies(episode),
        [f"Human ({dataset.upper()}, MANO)"] + [f"{LABELS.get(m, m)}  |  {label}" for m in methods],
    )
    robot = RobotHand.from_config(run_robot(st), dtype=torch.float32)
    T, hand, links = (
        (episode.num_frames if args.max_frames is None else min(args.max_frames, episode.num_frames)),
        episode.hand,
        robot_link_meshes(robot),
    )
    weights = (
        (proximity_contact(bodies, 0.0045).vertex_weights(hand) > 0)
        if dataset != "grab"
        else (ProximityContact.grab(episode.object_mesh, episode.object_poses).vertex_weights(hand) > 0)
    )
    with torch.no_grad():
        poses = {
            m: robot.link_poses(torch.as_tensor(q[m][:T], dtype=robot.dtype, device=robot.device))
            .detach()
            .cpu()
            .double()
            .numpy()
            for m in methods
        }
    center, normal = (
        smooth(hand.vertices[:T].mean(axis=1), 15),
        np.mean([hand.palmar_normal(t) for t in range(T)], axis=0),
    )
    normal /= np.linalg.norm(normal)
    up = np.array([1.0, 0.0, 0.0]) if abs(normal @ np.array([0.0, 0.0, 1.0])) > 0.9 else np.array([0.0, 0.0, 1.0])
    side = np.cross(normal, up)
    side /= np.linalg.norm(side)

    def object_meshes(t: int):
        return [
            (np.asarray(b.mesh.vertices) @ b.poses[t, :3, :3].T + b.poses[t, :3, 3], np.asarray(b.mesh.faces))
            for b in bodies
        ]

    radius = max(
        (
            float(
                np.percentile(
                    np.linalg.norm(
                        np.concatenate([hand.vertices[t], *[v for v, _ in object_meshes(t)]]) - center[t], axis=1
                    ),
                    90,
                )
            )
            for t in range(0, T, max(1, T // 30))
        ),
        default=0.08,
    )
    dist = 1.05 * float(np.clip(radius, 0.08, 0.15)) / np.sin(np.radians(args.fov / 2))
    views = [v / np.linalg.norm(v) for v in (normal + 0.35 * side + 0.25 * up, -normal + 0.35 * side + 0.35 * up)]

    def frames():
        for t in range(T):
            objs, act = object_meshes(t), np.flatnonzero(anchors.active[t])
            c, d, colors = (
                anchors.c[t, act],
                anchors.d[t, act],
                [region_color(REGIONS.index(anchors.region_names[k])) for k in act],
            )

            def base_scene(objs=objs, act=act, colors=colors, c=c, d=d) -> Scene:
                s = Scene(background=BACKGROUND, device=args.device)
                for v, f in objs:
                    s.add_mesh(v, f, color=OBJECT)
                for j in range(len(act)):
                    s.add_spheres(c[j : j + 1], 0.0035, color=colors[j])
                    s.add_segments(c[j : j + 1], c[j : j + 1] + 0.015 * d[j : j + 1], 0.0012, color=colors[j])
                return s

            s0, vc = base_scene(), np.tile(np.asarray(SKIN), (hand.num_vertices, 1))
            vc[weights[t]] = CONTACT
            s0.add_mesh(hand.vertices[t], hand.faces, vertex_colors=vc)
            scenes = [s0]
            for m in methods:
                s = base_scene()
                for li, v, f, is_pad in links:
                    P = poses[m][t, li]
                    s.add_mesh(v @ P[:3, :3].T + P[:3, 3], f, color=PAD if is_pad else ROBOT, smooth=False)
                scenes.append(s)
            tiles = [
                draw_text(
                    s.render(
                        look_at(center[t] + dist * view, center[t], up=up, fov_y=args.fov), args.width, args.height
                    ),
                    f"t = {t / hand.fps:5.2f} s   anchors {len(act)}"
                    if i == 0
                    else (f"contact {int(counts[methods[i - 1]][t])}/{len(act)}" if methods[i - 1] in counts else ""),
                    xy=(8, 8),
                    font_size=15,
                )
                for view in views
                for i, s in enumerate(scenes)
            ]
            yield compose_panels(tiles, titles=titles + [""] * len(titles), ncols=len(titles))

    out_dir = resolve_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{label}_{'_'.join(methods)}.mp4"
    write_mp4(path, frames(), fps=hand.fps * args.speed)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "sequence": seq,
                "methods": methods,
                "panels": titles[1:],
                "frames": T,
                "fps": hand.fps,
                "speed": args.speed,
                "hand_template": episode.meta.get("hand_template"),
                "run_dir": show_path(run_dir),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return path


def concat(paths: list[Path], out: Path) -> None:
    """Concatenate same-format MP4s without re-encoding (ffmpeg concat demuxer)."""
    import imageio_ffmpeg

    lst = out.with_suffix(".txt")
    lst.write_text("".join(ffmpeg_concat_entry(p, lst.parent) + "\n" for p in paths), encoding="utf-8")
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            lst.name,
            "-c",
            "copy",
            out.name,
        ],
        cwd=out.parent,
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--run-dir", dict(required=True, help="per-clip run dir of scripts/retarget/dexterous.py (grab_runs<tag>)")),
        (
            "--out-dir",
            dict(
                default=str(OUTPUTS_DIR / "videos" / "grab_to_robot_hand"),
                help="video folder (default: videos/grab_to_robot_hand under the outputs root)",
            ),
        ),
        ("--methods", dict(nargs="+", default=["contact_frax"])),
        ("--clips", dict(nargs="+", help="clip labels (default: every <label>.npz in --run-dir, sorted)")),
        ("--width", dict(type=int, default=480, help="panel width in pixels")),
        ("--height", dict(type=int, default=360, help="panel height in pixels")),
        *COMMON_CLI,
    ):
        p.add_argument(flag, **kw)
    args = p.parse_args(argv)
    run_dir = check_run_dir(p, args.run_dir)
    labels = args.clips or sorted(q.stem for q in run_dir.glob("*.npz"))
    if not labels:
        p.error(f"--run-dir {args.run_dir}: holds no <clip>.npz run")
    out_dir = resolve_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = {lb: out_dir / f"{lb}_{'_'.join(args.methods)}.mp4" for lb in labels}
    todo = [lb for lb in labels if not mp4[lb].is_file()]
    print(f"{len(labels)} clips, {len(labels) - len(todo)} already rendered, {len(todo)} to render", flush=True)
    t0, errors = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, (lb, sec, res) in enumerate(pool.map(render_clip, todo, [args] * len(todo)), 1):
            if res.startswith("ERROR"):
                errors.append((lb, res))
            print(
                f"[{time.perf_counter() - t0:7.1f}s] {i}/{len(todo)} {lb}: {sec:.1f}s "
                f"{res if res.startswith('ERROR') else ''}",
                flush=True,
            )
    if errors:
        print(f"{len(errors)} clips failed: {errors}", file=sys.stderr)
    if args.concat:
        done = [mp4[lb] for lb in labels if mp4[lb].is_file()]
        concat(done, out_dir / args.concat)
        print(f"concatenated {len(done)} clips into {show_path(out_dir / args.concat)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
