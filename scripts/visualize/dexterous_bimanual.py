"""Render two-hand GRAB, ARCTIC, or OakInk2 dexterous runs as MP4s."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from extreme_motion_retargeting.paths import OUTPUTS_DIR, show_path

_spec = importlib.util.spec_from_file_location(
    "emr_scripts_visualize_dexterous", Path(__file__).resolve().parent / "dexterous.py"
)
_single = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_single)
(
    BACKGROUND,
    CONTACT,
    OBJECT,
    PAD,
    ROBOT,
    SKIN,
    LABELS,
    COMMON_CLI,
    check_run_dir,
    concat,
    load_episode,
    load_stored,
    region_color,
    resolve_dir,
    robot_link_meshes,
    run_robot,
    smooth,
) = (
    getattr(_single, n)
    for n in (
        "BACKGROUND",
        "CONTACT",
        "OBJECT",
        "PAD",
        "ROBOT",
        "SKIN",
        "LABELS",
        "COMMON_CLI",
        "check_run_dir",
        "concat",
        "load_episode",
        "load_stored",
        "region_color",
        "resolve_dir",
        "robot_link_meshes",
        "run_robot",
        "smooth",
    )
)
LEFT_SKIN = (0.88, 0.72, 0.60)
TITLES = {
    "contact_frax": "EMR (Hand mesh only)",
    "contact_surface": "EMR (Hand mesh + Object mesh)",
    "contact_surface_strict": "EMR (Hand mesh + Object mesh, strict)",
    "interaction_mesh": "EMR (Keypoints + Object mesh)",
}
TITLES_WITH_PARTS = {"contact_frax": "EMR (fast preset + object parts)"}


def render_clip(label: str, args: argparse.Namespace) -> tuple[str, float, str]:
    """Render one clip in this (worker) process; returns ``(label, seconds, mp4 path or error)``."""
    t0 = time.perf_counter()
    try:
        path = _render(label, args)
    except Exception as exc:
        return label, time.perf_counter() - t0, f"ERROR {type(exc).__name__}: {exc}"
    return label, time.perf_counter() - t0, str(path)


def _render(label: str, args: argparse.Namespace) -> Path:
    import numpy as np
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
    cut, dataset, ch = st.get("max_frames"), st.get("dataset", "grab"), st.get("contact_hands", "both")
    if dataset in ("oakink2", "arctic"):
        clips = {
            s: clip_from_episode(
                load_episode(dataset, row["sequence"], st, args, side=s, contact_hands=ch), max_frames=cut
            )
            for s in ("right", "left")
        }
    else:
        clips = {
            s: make_grab_clip(
                row["sequence"],
                resolve_grab_root(args.grab_root),
                mano_dir=args.mano_dir,
                side=s,
                max_frames=cut,
                fps=st.get("fps", 30.0),
                crop=st.get("crop", "contact"),
                contact_pad_s=st.get("contact_pad_s", 0.5),
                hand_template=st.get("hand_template", "subject"),
                contact_hands=ch,
            )
            for s in ("right", "left")
        }
    stored = {
        "right": load_stored(run_dir / f"{label}.npz", args.methods),
        "left": load_stored(run_dir / f"{label}_left.npz", args.methods),
    }
    for s in ("right", "left"):
        if stored[s][1].num_frames != clips[s].num_frames:
            raise ValueError(f"stored {s} run has {stored[s][1].num_frames} frames, the episode {clips[s].num_frames}")
    T = clips["right"].num_frames if args.max_frames is None else min(args.max_frames, clips["right"].num_frames)
    robot = RobotHand.from_config(run_robot(st), dtype=torch.float32)
    links = robot_link_meshes(robot)
    with torch.no_grad():
        poses = {
            (s, m): robot.link_poses(torch.as_tensor(stored[s][0][m][:T], dtype=robot.dtype)).double().numpy()
            for s in ("right", "left")
            for m in args.methods
        }
    hands = {"right": clips["right"].hand, "left": clips["left"].hand}
    weights = {
        s: proximity_contact(object_bodies(clips[s].episode), 0.0045).vertex_weights(hands[s]) > 0
        for s in ("right", "left")
    }

    def unmirror(sd: str, v):
        return v if sd == "right" else v @ MIRROR_X

    vr, vl = hands["right"].vertices[:T].mean(1), hands["left"].vertices[:T].mean(1) @ MIRROR_X
    center, up = smooth(0.5 * (vr + vl), 15), np.array([0.0, 0.0, 1.0])
    side = np.cross((vl - vr).mean(0), up)
    side /= np.linalg.norm(side)
    bodies = object_bodies(clips["right"].episode)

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
                        np.concatenate(
                            [
                                hands["right"].vertices[t],
                                hands["left"].vertices[t] @ MIRROR_X,
                                *[v for v, _ in object_meshes(t)],
                            ]
                        )
                        - center[t],
                        axis=1,
                    ),
                    92,
                )
            )
            for t in range(0, T, max(1, T // 30))
        ),
        default=0.1,
    )
    dist = 1.05 * float(np.clip(radius, 0.1, 0.35)) / np.sin(np.radians(args.fov / 2))
    views = [v / np.linalg.norm(v) for v in (side + 0.45 * up, -side + 0.45 * up)]
    names = {**TITLES, **(TITLES_WITH_PARTS if st.get("object_parts") else {})}
    titles = [f"Human ({dataset.upper()}, both hands)"] + [
        f"{names.get(m, LABELS.get(m, m))}  |  {label}" for m in args.methods
    ]

    def frames():
        for t in range(T):
            objs = object_meshes(t)

            def base(objs=objs, t=t) -> Scene:
                s = Scene(background=BACKGROUND, device=args.device)
                for v, f in objs:
                    s.add_mesh(v, f, color=OBJECT)
                for sd in ("right", "left"):
                    an = stored[sd][1]
                    for j in np.flatnonzero(an.active[t]):
                        c, d, col = (
                            unmirror(sd, an.c[t, j][None]),
                            unmirror(sd, an.d[t, j][None]),
                            region_color(REGIONS.index(an.region_names[j])),
                        )
                        s.add_spheres(c, 0.0035, color=col)
                        s.add_segments(c, c + 0.015 * d, 0.0012, color=col)
                return s

            scenes = [base()]
            for sd, skin in (("right", SKIN), ("left", LEFT_SKIN)):
                h = hands[sd]
                vc = np.tile(np.asarray(skin), (h.num_vertices, 1))
                vc[weights[sd][t]] = CONTACT
                scenes[0].add_mesh(
                    unmirror(sd, h.vertices[t]),
                    h.faces if sd == "right" else np.ascontiguousarray(np.asarray(h.faces)[:, ::-1]),
                    vertex_colors=vc,
                )
            texts = [
                f"t = {t / hands['right'].fps:5.2f} s   anchors R {int(stored['right'][1].active[t].sum())} / L "
                f"{int(stored['left'][1].active[t].sum())}"
            ]
            for m in args.methods:
                s, counts = base(), []
                for sd in ("right", "left"):
                    for li, v, f, is_pad in links:
                        P = poses[(sd, m)][t, li]
                        s.add_mesh(
                            unmirror(sd, v @ P[:3, :3].T + P[:3, 3]),
                            f if sd == "right" else np.ascontiguousarray(np.asarray(f)[:, ::-1]),
                            color=PAD if is_pad else ROBOT,
                            smooth=False,
                        )
                    cnt = stored[sd][2].get(m)
                    counts.append(f"{int(cnt[t]) if cnt is not None else -1}/{int(stored[sd][1].active[t].sum())}")
                scenes.append(s)
                texts.append(f"contact R {counts[0]}  L {counts[1]}")
            tiles = [
                draw_text(
                    s.render(
                        look_at(center[t] + dist * view, center[t], up=up, fov_y=args.fov), args.width, args.height
                    ),
                    texts[i],
                    xy=(8, 8),
                    font_size=15,
                )
                for view in views
                for i, s in enumerate(scenes)
            ]
            yield compose_panels(tiles, titles=titles + [""] * len(titles), ncols=len(titles))

    out_dir = resolve_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{label}_bimanual_{'_'.join(args.methods)}.mp4"
    write_mp4(path, frames(), fps=hands["right"].fps * args.speed)
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--run-dir", dict(required=True, help="per-clip run dir of scripts/retarget/dexterous.py (grab_runs<tag>)")),
        (
            "--out-dir",
            dict(
                default=str(OUTPUTS_DIR / "videos" / "bimanual"),
                help="video folder (default: videos/bimanual under the outputs root)",
            ),
        ),
        ("--methods", dict(nargs="+", default=["contact_frax"])),
        ("--clips", dict(nargs="+", required=True, help="right-hand clip labels (the _left clips are found)")),
        ("--width", dict(type=int, default=560, help="panel width in pixels")),
        ("--height", dict(type=int, default=400, help="panel height in pixels")),
        *COMMON_CLI,
    ):
        p.add_argument(flag, **kw)
    args = p.parse_args(argv)
    check_run_dir(p, args.run_dir)
    t0, done, errors = time.perf_counter(), [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, (lb, sec, res) in enumerate(pool.map(render_clip, args.clips, [args] * len(args.clips)), 1):
            ok = not res.startswith("ERROR")
            print(
                f"[{time.perf_counter() - t0:7.1f}s] {i}/{len(args.clips)} {lb}: {sec:.1f}s "
                f"{show_path(res) if ok else res}",
                flush=True,
            )
            (done if ok else errors).append(Path(res) if ok else (lb, res))
    if errors:
        print(f"{len(errors)} clips failed: {errors}", file=sys.stderr)
    if args.concat and done:
        out = resolve_dir(args.out_dir) / args.concat
        concat(done, out)
        print(f"concatenated {len(done)} clips into {show_path(out)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
