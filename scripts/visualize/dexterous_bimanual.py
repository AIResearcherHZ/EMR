"""Render two-hand GRAB, ARCTIC or OakInk2 runs as MP4s: both human hands vs both SHARPA Wave hands, same object.

Reads the clips of ``scripts/retarget/dexterous.py --sides right left`` (``<clip>.npz`` and
``<clip>_left.npz`` in ``--run-dir``). The left hand was solved mirrored across the world YZ plane
(:mod:`extreme_motion_retargeting.tasks.dexterous.bimanual`); it is reflected back here, so the
left robot hand is drawn with the right hand's meshes mirrored, which is the vendor's left hand
(checked in the tests). Panels: the human hands (MANO, proximity-contact vertices in red) and the
robot hands of each ``--methods`` entry, from two directions perpendicular to the line between the
hands. A per-frame overlay gives the anchors each robot hand establishes (App. G).

The clips are rebuilt with the run's settings, including the first ``--max-frames`` frames of a run made
with that option. ``--run-dir`` and ``--out-dir`` resolve as in ``scripts/visualize/dexterous.py``
(absolute; repository-relative when the first folder exists in the repository; else under the outputs
root); ``--out-dir`` defaults to ``videos/bimanual`` under the outputs root. Exits 1 when a clip fails to
render, 2 when ``--run-dir`` is missing.

Example::

    uv run --extra vis python scripts/visualize/dexterous_bimanual.py --run-dir outputs/bimanual/grab_runs \\
        --clips s1_binoculars_see_1 s1_gamecontroller_play_1 --jobs 2 --concat bimanual.mp4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("emr_scripts_visualize_dexterous",
                                               Path(__file__).resolve().parent / "dexterous.py")
_single = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_single)
(BACKGROUND, CONTACT, OBJECT, PAD, ROBOT, SKIN, LABELS, check_run_dir, concat, load_stored, region_color,
 resolve_dir, robot_link_meshes, run_robot, smooth) = (
    getattr(_single, n) for n in ("BACKGROUND", "CONTACT", "OBJECT", "PAD", "ROBOT", "SKIN", "LABELS", "check_run_dir",
                                  "concat", "load_stored", "region_color", "resolve_dir", "robot_link_meshes",
                                  "run_robot", "smooth"))

from extreme_motion_retargeting.paths import OUTPUTS_DIR, resolve_repo_path, show_path  # noqa: E402

LEFT_SKIN = (0.88, 0.72, 0.60)
# EMR's modes, named by the human representation (contact_frax with --object-parts collides with the object's parts).
TITLES = {"contact_frax": "EMR (Hand mesh only)", "contact_surface": "EMR (Hand mesh + Object mesh)",
          "contact_surface_strict": "EMR (Hand mesh + Object mesh, strict)",
          "interaction_mesh": "EMR (Keypoints + Object mesh)"}
TITLES_WITH_PARTS = {"contact_frax": "EMR (fast preset + object parts)"}


def render_clip(label: str, args: argparse.Namespace) -> tuple[str, float, str]:
    t0 = time.perf_counter()
    try:
        path = _render(label, args)
    except Exception as exc:  # keep going with the other clips
        return label, time.perf_counter() - t0, f"ERROR {type(exc).__name__}: {exc}"
    return label, time.perf_counter() - t0, str(path)  # in-memory only (printed via show_path)


def _render(label: str, args: argparse.Namespace) -> Path:
    import torch

    from extreme_motion_retargeting.contact.sources import proximity_contact
    from extreme_motion_retargeting.datasets.bodies import object_bodies
    from extreme_motion_retargeting.datasets.grab import MIRROR_X, resolve_grab_root
    from extreme_motion_retargeting.eval.grab_bench import clip_from_episode, make_grab_clip
    from extreme_motion_retargeting.human.regions import REGIONS
    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.vis import Scene, compose_panels, draw_text, look_at
    from extreme_motion_retargeting.vis.video import write_mp4

    torch.set_num_threads(args.threads)
    run_dir = resolve_dir(args.run_dir)
    row = json.loads((run_dir / f"{label}.json").read_text(encoding="utf-8"))
    st = row.get("settings", {})
    kw = dict(fps=st.get("fps", 30.0), crop=st.get("crop", "contact"), contact_pad_s=st.get("contact_pad_s", 0.5),
              hand_template=st.get("hand_template", "subject"), contact_hands=st.get("contact_hands", "both"))
    cut = st.get("max_frames")  # a run of retarget/dexterous.py --max-frames N keeps the first N frames
    dataset = st.get("dataset", "grab")
    if dataset == "oakink2":
        from extreme_motion_retargeting.datasets.oakink2 import load_oakink2_clip, read_oakink2_manifest

        entry = {c["id"]: c for c in read_oakink2_manifest(resolve_repo_path(args.oakink2_manifest))}[row["sequence"]]
        clips = {s: clip_from_episode(load_oakink2_clip(entry, args.oakink2_root, mano_dir=args.mano_dir, fps=kw["fps"],
                                                        pad_s=kw["contact_pad_s"], side=s), max_frames=cut)
                 for s in ("right", "left")}
    elif dataset == "arctic":
        from extreme_motion_retargeting.datasets.arctic import load_arctic_sequence

        kw.pop("hand_template")
        clips = {s: clip_from_episode(load_arctic_sequence(row["sequence"], args.arctic_root, mano_dir=args.mano_dir,
                                                           side=s, **kw), max_frames=cut) for s in ("right", "left")}
    else:
        root = resolve_grab_root(args.grab_root)
        clips = {s: make_grab_clip(row["sequence"], root, mano_dir=args.mano_dir, side=s, max_frames=cut, **kw)
                 for s in ("right", "left")}
    stored = {"right": load_stored(run_dir / f"{label}.npz", args.methods),
              "left": load_stored(run_dir / f"{label}_left.npz", args.methods)}
    for s in ("right", "left"):
        if stored[s][1].num_frames != clips[s].num_frames:
            raise ValueError(f"stored {s} run has {stored[s][1].num_frames} frames, the episode {clips[s].num_frames} "
                             f"(run settings: max_frames {cut}, crop {kw['crop']})")
    T = clips["right"].num_frames if args.max_frames is None else min(args.max_frames, clips["right"].num_frames)
    robot = RobotHand.from_config(run_robot(st), dtype=torch.float32)  # the run's robot
    links = robot_link_meshes(robot)
    poses = {}
    with torch.no_grad():
        for s in ("right", "left"):
            for m in args.methods:
                qt = torch.as_tensor(stored[s][0][m][:T], dtype=robot.dtype)
                poses[(s, m)] = robot.link_poses(qt).double().numpy()
    ep = clips["right"].episode
    hands = {"right": clips["right"].hand, "left": clips["left"].hand}
    weights = {s: proximity_contact(object_bodies(clips[s].episode), 0.0045).vertex_weights(hands[s]) > 0
               for s in ("right", "left")}
    unmirror = {"right": lambda v: v, "left": lambda v: v @ MIRROR_X}
    # Camera: both hands' centroid, viewed across the line between the hands.
    vr = hands["right"].vertices[:T].mean(1)
    vl = hands["left"].vertices[:T].mean(1) @ MIRROR_X
    center = smooth(0.5 * (vr + vl), 15)
    up = np.array([0.0, 0.0, 1.0])
    axis = (vl - vr).mean(0)
    side = np.cross(axis, up)
    side /= np.linalg.norm(side)
    bodies = object_bodies(ep)  # the right-hand episode: the unmirrored object (one body, or an articulated one)

    def object_meshes(t: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(np.asarray(b.mesh.vertices) @ b.poses[t, :3, :3].T + b.poses[t, :3, 3], np.asarray(b.mesh.faces))
                for b in bodies]

    radius = 0.0
    for t in range(0, T, max(1, T // 30)):
        pts = np.concatenate([hands["right"].vertices[t], hands["left"].vertices[t] @ MIRROR_X,
                              *[v for v, _ in object_meshes(t)]])
        radius = max(radius, float(np.percentile(np.linalg.norm(pts - center[t], axis=1), 92)))
    radius = float(np.clip(radius, 0.1, 0.35))
    dist = 1.05 * radius / np.sin(np.radians(args.fov / 2))
    views = [side + 0.45 * up, -side + 0.45 * up]
    views = [v / np.linalg.norm(v) for v in views]
    names = {**TITLES, **(TITLES_WITH_PARTS if st.get("object_parts") else {})}
    titles = [f"Human ({dataset.upper()}, both hands)"] + [f"{names.get(m, LABELS.get(m, m))}  |  {label}"
                                                           for m in args.methods]

    def frames():
        for t in range(T):
            objs = object_meshes(t)

            def base(objs=objs, t=t) -> Scene:
                s = Scene(background=BACKGROUND, device=args.device)
                for v, f in objs:
                    s.add_mesh(v, f, color=OBJECT)
                for sd in ("right", "left"):
                    an = stored[sd][1]
                    act = np.flatnonzero(an.active[t])
                    for j in act:
                        c = unmirror[sd](an.c[t, j][None])
                        d = unmirror[sd](an.d[t, j][None])
                        color = region_color(REGIONS.index(an.region_names[j]))
                        s.add_spheres(c, 0.0035, color=color)
                        s.add_segments(c, c + 0.015 * d, 0.0012, color=color)
                return s

            scenes = [base()]
            for sd, skin in (("right", SKIN), ("left", LEFT_SKIN)):
                h = hands[sd]
                vc = np.tile(np.asarray(skin), (h.num_vertices, 1))
                vc[weights[sd][t]] = CONTACT
                faces = h.faces if sd == "right" else np.ascontiguousarray(np.asarray(h.faces)[:, ::-1])
                scenes[0].add_mesh(unmirror[sd](h.vertices[t]), faces, vertex_colors=vc)
            texts = [f"t = {t / hands['right'].fps:5.2f} s   anchors R {int(stored['right'][1].active[t].sum())}"
                     f" / L {int(stored['left'][1].active[t].sum())}"]
            for m in args.methods:
                s = base()
                counts = []
                for sd in ("right", "left"):
                    for li, v, f, is_pad in links:
                        P = poses[(sd, m)][t, li]
                        x = v @ P[:3, :3].T + P[:3, 3]
                        s.add_mesh(unmirror[sd](x), f if sd == "right" else np.ascontiguousarray(np.asarray(f)[:, ::-1]),
                                   color=PAD if is_pad else ROBOT, smooth=False)
                    cnt = stored[sd][2].get(m)
                    counts.append(f"{int(cnt[t]) if cnt is not None else -1}/{int(stored[sd][1].active[t].sum())}")
                scenes.append(s)
                texts.append(f"contact R {counts[0]}  L {counts[1]}")
            tiles = []
            for view in views:
                cam = look_at(center[t] + dist * view, center[t], up=up, fov_y=args.fov)
                for i, s in enumerate(scenes):
                    tiles.append(draw_text(s.render(cam, args.width, args.height), texts[i], xy=(8, 8), font_size=15))
            yield compose_panels(tiles, titles=titles + [""] * len(titles), ncols=len(titles))

    out_dir = resolve_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{label}_bimanual_{'_'.join(args.methods)}.mp4"
    write_mp4(path, frames(), fps=hands["right"].fps * args.speed)
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out-dir", default=str(OUTPUTS_DIR / "videos" / "bimanual"),
                   help="video folder (default: videos/bimanual under the outputs root)")
    p.add_argument("--methods", nargs="+", default=["contact_frax"])
    p.add_argument("--clips", nargs="+", required=True, help="right-hand clip labels (the _left clips are found)")
    p.add_argument("--grab-root", default=None)
    p.add_argument("--arctic-root", default=None, help="ARCTIC root for runs of --dataset arctic")
    p.add_argument("--oakink2-root", default=None, help="OakInk2 root for runs of --dataset oakink2")
    p.add_argument("--oakink2-manifest", default="extreme_motion_retargeting/configs/datasets/oakink2_sub48.json",
                   help="OakInk2 manifest the runs used (repository-relative)")
    p.add_argument("--mano-dir", default=None)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--width", type=int, default=560)
    p.add_argument("--height", type=int, default=400)
    p.add_argument("--fov", type=float, default=35.0)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--concat", default=None)
    args = p.parse_args(argv)
    check_run_dir(p, args.run_dir)
    t0 = time.perf_counter()
    done, errors = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, (lb, sec, res) in enumerate(pool.map(render_clip, args.clips, [args] * len(args.clips)), 1):
            ok = not res.startswith("ERROR")
            print(f"[{time.perf_counter() - t0:7.1f}s] {i}/{len(args.clips)} {lb}: {sec:.1f}s "
                  f"{show_path(res) if ok else res}", flush=True)
            if ok:
                done.append(Path(res))
            else:
                errors.append((lb, res))
    if errors:
        print(f"{len(errors)} clips failed: {errors}", file=sys.stderr)
    if args.concat and done:
        out = resolve_dir(args.out_dir) / args.concat
        concat(done, out)
        print(f"concatenated {len(done)} clips into {show_path(out)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
