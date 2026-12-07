"""Render stored GRAB -> robot hand runs as MP4s (human MANO hand vs. robot hand), one per clip, and
optionally concatenate them into one long video.

Panels (left to right): the GRAB right hand (MANO) with the object, its proximity-contact vertices
tinted red; then one panel per method with the SHARPA Wave at that method's trajectory, in the same
world frame and with the same camera. Every panel shows the active contact force targets (spheres
colored by region, with a short segment along the push direction). The top row looks at the palm,
the bottom row at the back of the hand. A per-frame overlay gives the number of anchors the method
establishes (App. G, Eq. 15). The clip name is shown in the method panel titles.

Trajectories and anchors are read from ``<run-dir>/<clip>.npz`` written by
``scripts/retarget/dexterous.py`` (``--methods``: any method stored there), and the episode is loaded
with the settings the run was made with (frame rate, contact crop and pad, hand template, and the
first ``--max-frames`` frames of a run made with that option), so the video matches the scored run.

Roots: GRAB / MANO from ``EMR_GRAB_DIR`` / ``EMR_MANO_DIR`` (default under the data root).
``--run-dir`` and ``--out-dir`` are absolute, or relative to the repository when their first folder
exists in it (``outputs/grab_to_robot_hand/grab_runs``), else relative to the outputs root
(``EMR_OUTPUTS_DIR``), where ``scripts/retarget/dexterous.py`` writes (``grab_to_robot_hand/grab_runs``).
``--out-dir`` defaults to ``videos/grab_to_robot_hand`` under the outputs root. Needs the ``vis`` extra
for MP4 output. Exits 1 when a clip fails to render, 2 when ``--run-dir`` is missing or holds no run.

Example::

    uv run --extra vis python scripts/visualize/dexterous.py \\
        --run-dir outputs/grab_to_robot_hand/grab_runs --out-dir outputs/videos/grab_to_robot_hand \\
        --methods contact_frax --jobs 4 --concat contact_frax_all.mp4
"""

from __future__ import annotations

import argparse
import colorsys
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from extreme_motion_retargeting._platform import ffmpeg_concat_entry
from extreme_motion_retargeting.paths import OUTPUTS_DIR, REPO_ROOT, resolve_repo_path, show_path

LABELS = {"contact_frax": "Hand mesh only", "contact_surface": "Hand mesh + Object mesh",
          "contact_surface_strict": "Hand mesh + Object mesh (strict)", "interaction_mesh": "Keypoints + Object mesh"}
SKIN = (0.93, 0.78, 0.66)
CONTACT = (0.86, 0.22, 0.22)
OBJECT = (0.62, 0.78, 0.62)
ROBOT = (0.72, 0.74, 0.78)
PAD = (0.40, 0.58, 0.86)
BACKGROUND = (0.97, 0.97, 0.97)


def region_color(k: int) -> tuple[float, float, float]:
    """Distinct color per human region (golden-ratio HSV wheel)."""
    return colorsys.hsv_to_rgb((k * 0.61803398875) % 1.0, 0.75, 0.95)


def resolve_dir(path: str | Path) -> Path:
    """A run or output folder: as given when absolute; relative to the repository when its first folder exists
    there (``outputs/grab_to_robot_hand/grab_runs``, the meaning before 0.1.9); else relative to the outputs root
    (``grab_to_robot_hand/grab_runs``, as ``scripts/retarget/dexterous.py`` prints it when the outputs root is
    outside the repository)."""
    path = Path(path)
    if path.is_absolute():
        return path
    if not path.parts or (REPO_ROOT / path.parts[0]).exists():
        return REPO_ROOT / path
    return OUTPUTS_DIR / path


def check_run_dir(parser: argparse.ArgumentParser, spec: str) -> Path:
    """``--run-dir`` resolved by :func:`resolve_dir`; a missing folder is a usage error (exit 2)."""
    run_dir = resolve_dir(spec)
    if not run_dir.is_dir():
        parser.error(f"--run-dir {spec}: no such folder in the repository or the outputs root (EMR_OUTPUTS_DIR)")
    return run_dir


def stored_key(files: list[str], method: str) -> str | None:
    """``q_<method>`` when a stored npz holds it, else None."""
    return f"q_{method}" if f"q_{method}" in files else None


def load_stored(path: Path, methods: list[str]):
    """Trajectories, anchors and per-frame established-anchor counts of a stored run."""
    from extreme_motion_retargeting.contact.anchors import ContactAnchors

    with np.load(path) as data:
        keys = {m: stored_key(data.files, m) for m in methods}
        missing = [m for m, k in keys.items() if k is None]
        if missing:
            raise KeyError(f"{path.name} stores no trajectory of {missing}")
        q = {m: np.asarray(data[k]) for m, k in keys.items()}
        anchors = ContactAnchors.from_npz_dict(data, "anchors_")
        counts = {}
        for m, k in keys.items():
            name = k[2:]
            frame, est = f"metrics_{name}_records_frame", f"metrics_{name}_records_established"
            if frame in data and est in data:
                counts[m] = np.bincount(data[frame][data[est].astype(bool)], minlength=anchors.num_frames)
    return q, anchors, counts


def robot_link_meshes(robot) -> list[tuple[int, np.ndarray, np.ndarray, bool]]:
    """``(link index, vertices in the link frame, faces, is_pad)`` of every visual mesh
    (``is_pad`` marks the fingertip elastomers, the tactile pads, drawn in a second color)."""
    import trimesh

    tactile_links = {c for link, comps in robot.config.pad_geometry.items() for c in comps if c != link}
    out = []
    for link, specs in robot.kinematics.visual.items():
        if not specs:
            continue
        parts = [s.load() for s in specs]
        mesh = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
        is_pad = ("elastomer" in link) or (link in tactile_links)
        out.append((robot.link_index[link], np.asarray(mesh.vertices), np.asarray(mesh.faces), is_pad))
    return out


def run_robot(settings: dict) -> str:
    """The robot hand of a stored run: ``settings["robot"]`` when the run recorded it, else the robot
    of its task config (``settings["task_config"]``, repository-relative; runs of
    ``scripts/retarget/dexterous.py`` record only that), else SHARPA Wave (old runs)."""
    if settings.get("robot"):
        return str(settings["robot"])
    if settings.get("task_config"):
        from extreme_motion_retargeting.tasks.dexterous.config import load_task_config

        return load_task_config(resolve_repo_path(settings["task_config"])).robot
    return "sharpa_wave"


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average along axis 0 (edge-padded), for a steady camera."""
    if window <= 1 or len(x) < 2:
        return x
    pad = window // 2
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)])
    kernel = np.ones(window) / window
    return np.stack([np.convolve(xp[:, j], kernel, mode="valid")[: len(x)] for j in range(x.shape[1])], axis=1)


def render_clip(label: str, args: argparse.Namespace) -> tuple[str, float, str]:
    """Render one clip in this (worker) process; returns ``(label, seconds, mp4 path or error)``."""
    t0 = time.perf_counter()
    try:
        path = _render(label, args)
    except Exception as exc:  # report and keep going with the other clips
        return label, time.perf_counter() - t0, f"ERROR {type(exc).__name__}: {exc}"
    return label, time.perf_counter() - t0, show_path(path)


def _render(label: str, args: argparse.Namespace) -> Path:
    import torch

    from extreme_motion_retargeting.contact.sources import ProximityContact, proximity_contact
    from extreme_motion_retargeting.datasets.bodies import object_bodies
    from extreme_motion_retargeting.datasets.grab import load_grab_sequence, resolve_grab_root
    from extreme_motion_retargeting.human.regions import REGIONS
    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.vis import Scene, compose_panels, draw_text, look_at
    from extreme_motion_retargeting.vis.video import write_mp4

    torch.set_num_threads(args.threads)
    run_dir = resolve_dir(args.run_dir)
    row = json.loads((run_dir / f"{label}.json").read_text(encoding="utf-8"))
    settings = row.get("settings", {})
    seq = row.get("sequence") or label.replace("_", "/", 1) + ".npz"
    methods = list(args.methods)
    # Load the episode exactly as the run did, so the stored anchors / trajectories match.
    dataset = settings.get("dataset", "grab")
    if dataset == "oakink2":
        from extreme_motion_retargeting.datasets.oakink2 import load_oakink2_clip, read_oakink2_manifest

        clips = {c["id"]: c for c in read_oakink2_manifest(resolve_repo_path(args.oakink2_manifest))}
        clip_id = row["sequence"]
        episode = load_oakink2_clip(clips[clip_id], args.oakink2_root, mano_dir=args.mano_dir,
                                    fps=settings.get("fps", 30.0), pad_s=settings.get("contact_pad_s", 0.5),
                                    side=row.get("side", "right"))
    elif dataset == "arctic":
        from extreme_motion_retargeting.datasets.arctic import load_arctic_sequence

        episode = load_arctic_sequence(
            row["sequence"], args.arctic_root, mano_dir=args.mano_dir, fps=settings.get("fps", 30.0),
            crop=settings.get("crop", "contact"), contact_pad_s=settings.get("contact_pad_s", 0.5),
            side="right", contact_hands=settings.get("contact_hands"))
    else:
        episode = load_grab_sequence(
            seq, resolve_grab_root(args.grab_root), mano_dir=args.mano_dir, fps=settings.get("fps", 30.0),
            crop=settings.get("crop", "contact"), contact_pad_s=settings.get("contact_pad_s", 0.5),
            hand_template=settings.get("hand_template", "subject"))
    q, anchors, counts = load_stored(run_dir / f"{label}.npz", methods)
    run_max = settings.get("max_frames")
    if run_max is not None and int(run_max) < episode.num_frames:
        # a run of retarget/dexterous.py --max-frames N keeps the first N frames of the loaded clip
        from extreme_motion_retargeting.eval.bench import cut_clip

        episode, _ = cut_clip(episode, anchors, slice(0, int(run_max)))
    if anchors.num_frames != episode.num_frames:
        raise ValueError(f"stored run has {anchors.num_frames} frames, the episode {episode.num_frames} "
                         f"(run settings: max_frames {run_max}, crop {settings.get('crop', 'contact')})")
    bodies = object_bodies(episode)  # one rigid body, or an articulated object's bodies
    titles = [f"Human ({dataset.upper()}, MANO)"] + [f"{LABELS.get(m, m)}  |  {label}" for m in methods]
    robot = RobotHand.from_config(run_robot(settings), dtype=torch.float32)  # the run's robot
    T = episode.num_frames if args.max_frames is None else min(args.max_frames, episode.num_frames)
    hand = episode.hand
    if dataset != "grab":
        weights = proximity_contact(bodies, 0.0045).vertex_weights(hand) > 0
    else:
        weights = ProximityContact.grab(episode.object_mesh, episode.object_poses).vertex_weights(hand) > 0
    links = robot_link_meshes(robot)
    poses = {}
    with torch.no_grad():
        for m in methods:
            qt = torch.as_tensor(q[m][:T], dtype=robot.dtype, device=robot.device)
            poses[m] = robot.link_poses(qt).detach().cpu().double().numpy()

    # Camera: follow the smoothed hand centroid from fixed palmar / dorsal directions.
    center = smooth(hand.vertices[:T].mean(axis=1), 15)
    normal = np.mean([hand.palmar_normal(t) for t in range(T)], axis=0)
    normal /= np.linalg.norm(normal)
    up = np.array([0.0, 0.0, 1.0])
    if abs(normal @ up) > 0.9:
        up = np.array([1.0, 0.0, 0.0])
    side = np.cross(normal, up)
    side /= np.linalg.norm(side)

    def object_meshes(t: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(np.asarray(b.mesh.vertices) @ b.poses[t, :3, :3].T + b.poses[t, :3, 3], np.asarray(b.mesh.faces))
                for b in bodies]

    radius = 0.0
    for t in range(0, T, max(1, T // 30)):
        pts = np.concatenate([hand.vertices[t], *[v for v, _ in object_meshes(t)]])
        radius = max(radius, float(np.percentile(np.linalg.norm(pts - center[t], axis=1), 90)))
    radius = float(np.clip(radius, 0.08, 0.15))
    dist = 1.05 * radius / np.sin(np.radians(args.fov / 2))
    views = {"palm": normal + 0.35 * side + 0.25 * up, "back": -normal + 0.35 * side + 0.35 * up}
    views = {k: v / np.linalg.norm(v) for k, v in views.items()}

    def frames():
        for t in range(T):
            objs = object_meshes(t)
            act = np.flatnonzero(anchors.active[t])
            c, d = anchors.c[t, act], anchors.d[t, act]
            colors = np.array([region_color(REGIONS.index(anchors.region_names[k])) for k in act]).reshape(-1, 3)

            def base_scene(objs=objs, act=act, colors=colors, c=c, d=d) -> Scene:
                s = Scene(background=BACKGROUND, device=args.device)
                for v, f in objs:
                    s.add_mesh(v, f, color=OBJECT)
                for j in range(len(act)):
                    color = tuple(colors[j])
                    s.add_spheres(c[j: j + 1], 0.0035, color=color)
                    s.add_segments(c[j: j + 1], c[j: j + 1] + 0.015 * d[j: j + 1], 0.0012, color=color)
                return s

            scenes = []
            s = base_scene()
            vc = np.tile(np.asarray(SKIN), (hand.num_vertices, 1))
            vc[weights[t]] = CONTACT
            s.add_mesh(hand.vertices[t], hand.faces, vertex_colors=vc)
            scenes.append(s)
            for m in methods:
                s = base_scene()
                for li, v, f, is_pad in links:
                    P = poses[m][t, li]
                    s.add_mesh(v @ P[:3, :3].T + P[:3, 3], f, color=PAD if is_pad else ROBOT, smooth=False)
                scenes.append(s)
            tiles = []
            for view in views.values():
                cam = look_at(center[t] + dist * view, center[t], up=up, fov_y=args.fov)
                for i, s in enumerate(scenes):
                    img = s.render(cam, args.width, args.height)
                    if i == 0:
                        text = f"t = {t / hand.fps:5.2f} s   anchors {len(act)}"
                    else:
                        m = methods[i - 1]
                        k = int(counts[m][t]) if m in counts else -1
                        text = f"contact {k}/{len(act)}" if k >= 0 else ""
                    tiles.append(draw_text(img, text, xy=(8, 8), font_size=15))
            yield compose_panels(tiles, titles=titles + [""] * len(titles), ncols=len(titles))

    out_dir = resolve_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{label}_{'_'.join(methods)}.mp4"
    write_mp4(path, frames(), fps=hand.fps * args.speed)
    meta = {"sequence": seq, "methods": methods, "panels": titles[1:], "frames": T, "fps": hand.fps,
            "speed": args.speed, "hand_template": episode.meta.get("hand_template"),
            "run_dir": show_path(run_dir)}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return path


def concat(paths: list[Path], out: Path) -> None:
    """Concatenate same-format MP4s without re-encoding (ffmpeg concat demuxer)."""
    import imageio_ffmpeg

    lst = out.with_suffix(".txt")
    lst.write_text("".join(ffmpeg_concat_entry(p, lst.parent) + "\n" for p in paths), encoding="utf-8")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", lst.name, "-c", "copy", out.name], cwd=out.parent, check=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="per-clip run dir of scripts/retarget/dexterous.py (grab_runs<tag>)")
    p.add_argument("--out-dir", default=str(OUTPUTS_DIR / "videos" / "grab_to_robot_hand"),
                   help="video folder (default: videos/grab_to_robot_hand under the outputs root)")
    p.add_argument("--methods", nargs="+", default=["contact_frax"])
    p.add_argument("--clips", nargs="+", help="clip labels (default: every <label>.npz in --run-dir, sorted)")
    p.add_argument("--grab-root", default=None, help="GRAB root (default $EMR_GRAB_DIR or <data>/raw_datasets/dexterous/grab)")
    p.add_argument("--arctic-root", default=None, help="ARCTIC root for runs of --dataset arctic (default $EMR_ARCTIC_DIR)")
    p.add_argument("--oakink2-root", default=None, help="OakInk2 root for runs of --dataset oakink2 (default $EMR_OAKINK2_DIR)")
    p.add_argument("--oakink2-manifest", default="extreme_motion_retargeting/configs/datasets/oakink2_sub48.json",
                   help="OakInk2 manifest the runs used (repository-relative)")
    p.add_argument("--mano-dir", default=None, help="MANO directory (default $EMR_MANO_DIR or <data>/body_models)")
    p.add_argument("--jobs", type=int, default=1, help="clips rendered in parallel")
    p.add_argument("--threads", type=int, default=1, help="torch threads per job")
    p.add_argument("--device", default="cpu", help="render device")
    p.add_argument("--width", type=int, default=480, help="panel width in pixels")
    p.add_argument("--height", type=int, default=360, help="panel height in pixels")
    p.add_argument("--fov", type=float, default=35.0, help="vertical field of view in degrees")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed factor")
    p.add_argument("--max-frames", type=int, default=None,
                   help="render only the first frames (a run made with --max-frames is rendered on its own frames)")
    p.add_argument("--concat", default=None, help="file name (in --out-dir) of the concatenated video")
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
    t0 = time.perf_counter()
    errors = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, (lb, sec, res) in enumerate(pool.map(render_clip, todo, [args] * len(todo)), 1):
            if res.startswith("ERROR"):
                errors.append((lb, res))
            print(f"[{time.perf_counter() - t0:7.1f}s] {i}/{len(todo)} {lb}: {sec:.1f}s "
                  f"{res if res.startswith('ERROR') else ''}", flush=True)
    if errors:
        print(f"{len(errors)} clips failed: {errors}", file=sys.stderr)
    if args.concat:
        done = [mp4[lb] for lb in labels if mp4[lb].is_file()]
        concat(done, out_dir / args.concat)
        print(f"concatenated {len(done)} clips into {show_path(out_dir / args.concat)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
