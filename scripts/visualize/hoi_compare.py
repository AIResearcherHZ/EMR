"""Compare HOI results of several methods on the same clips: video and contact sheet per clip."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

from extreme_motion_retargeting._platform import pin_process_to_cores, pinned_command

_hoi_spec = importlib.util.spec_from_file_location(
    "emr_scripts_visualize_hoi", Path(__file__).resolve().parent / "hoi.py"
)
_hoi_mod = importlib.util.module_from_spec(_hoi_spec)
_hoi_spec.loader.exec_module(_hoi_mod)
HAND_COLOR, HUMAN_COLOR, OBJECT_COLOR, TABLE_COLOR, camera_for = (
    _hoi_mod.HAND_COLOR,
    _hoi_mod.HUMAN_COLOR,
    _hoi_mod.OBJECT_COLOR,
    _hoi_mod.TABLE_COLOR,
    _hoi_mod.camera_for,
)
skeleton22, build_hoi_human_scene, build_hoi_robot_scene = (
    _hoi_mod.skeleton22,
    _hoi_mod.build_hoi_human_scene,
    _hoi_mod.build_hoi_robot_scene,
)
GATE_COLOR, HOVER_COLOR, ANCHOR_RADIUS, ANCHOR_COLORS = (
    (0.9, 0.12, 0.12),
    (0.95, 0.9, 0.1),
    0.005,
    {"right": (0.0, 0.8, 1.0), "left": (1.0, 0.1, 0.85)},
)


def parse_cores(text: str | None) -> list[int]:
    out: list[int] = []
    for part in filter(None, (text or "").split(",")):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def resolve(p: str | Path) -> Path:
    from extreme_motion_retargeting import paths

    return Path(p) if Path(p).is_absolute() else paths.OUTPUTS_DIR / p


def run_files(spec: str, clip_name: str | None) -> tuple[str, Path, Path | None]:
    """``label=DIR`` / ``label=FILE.npz`` -> (label, result, evaluation json or None)."""
    label, _, p = spec.partition("=")
    if not p:
        raise SystemExit(f"--run {spec!r}: expected label=path")
    path = resolve(p)
    if path.suffix == ".npz":
        res, ev = path, path.parent / "eval" / f"{path.stem}.json"
    elif clip_name is None:
        raise SystemExit(f"--run {spec!r} is a directory: give --clips")
    else:
        res, ev = path / f"{clip_name}.npz", path / "eval" / f"{clip_name}.json"
    return label, res, (ev if ev.is_file() else None)


def _smooth(x, k: int = 15):
    import numpy as np

    ker, pad = np.ones(k) / k, np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], ker, mode="valid") for i in range(x.shape[1])], 1)


def _side_dir(pelvis, obj, back: bool):
    import numpy as np

    f = obj[:2] - pelvis[:2]
    f = f / max(np.linalg.norm(f), 1e-6)
    f3 = np.array([f[0], f[1], 0.0])
    d = -0.35 * f3 + 0.95 * np.cross([0.0, 0.0, 1.0], f3) * (-1.0 if back else 1.0) + np.array([0.0, 0.0, 0.35])
    return d / np.linalg.norm(d)


class ClipComparison:
    """The human and the runs of one clip, rendered frame by frame."""

    def __init__(
        self,
        clip_id: str | None,
        runs: list[tuple[str, Path, Path | None]],
        width: int,
        height: int,
        distance: float,
        close: float,
        back: bool,
    ):
        import numpy as np
        from scipy.spatial import cKDTree
        from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
        from extreme_motion_retargeting.eval.hoi import ObjectSDF
        from extreme_motion_retargeting.tasks.hoi import HOIResult
        from extreme_motion_retargeting.vis.robot import RobotRenderer

        self.runs = []
        for label, res_path, ev_path in runs:
            if not res_path.is_file():
                raise FileNotFoundError(f"{label}: no result {res_path.name}")
            self.runs.append(
                (
                    label,
                    HOIResult.load(res_path),
                    json.loads(ev_path.read_text(encoding="utf-8")) if ev_path is not None else None,
                )
            )
        r0 = self.runs[0][1]
        self.clip = clip = load_hoi_clip(
            clip_id or r0.meta.get("input", {}).get("clip_id") or r0.clip, max_frames=r0.meta.get("max_frames")
        )
        for label, r, _ in self.runs:
            if not np.array_equal(np.asarray(r.frames), np.asarray(r0.frames)):
                raise ValueError(f"{label}: other frames than {self.runs[0][0]} on {r0.clip}")
        self.name, self.n, self.size, self.distance, self.close, self.back = (
            r0.clip,
            min(r.num_frames for _, r, _ in self.runs),
            (width, height),
            distance,
            close,
            back,
        )
        self.renderers: dict[str, object] = {}
        for _, r, _ in self.runs:
            if r.robot not in self.renderers:
                self.renderers[r.robot] = RobotRenderer(r.robot, width, height, view="visual")
        self.dofs = [r.joints(list(self.renderers[r.robot].model.joint_names)) for _, r, _ in self.runs]
        self.gate, self.hover = [], []
        for _, _r, ev in self.runs:
            for key, dst in (("hand_obj_gt5_list", self.gate), ("hover_break_list", self.hover)):
                g = np.zeros(self.n, dtype=bool)
                for s in ("right", "left"):
                    idx = np.asarray((ev or {}).get(f"{s}_{key}") or [], dtype=np.int64)
                    g[idx[idx < self.n]] = True
                dst.append(g)
        cav = bool(clip.meta.get("object_open_cavity", False))
        self.sdfs = [
            ObjectSDF.build(p.vertices, p.faces, cav, label=f"{clip.meta.get('object', 'object')}_{p.name}")
            for p in clip.parts
        ]
        frs = np.asarray(r0.frames, dtype=np.int64)
        Ph, self.h_dist, self._ctx = clip.part_poses()[frs], np.full((len(frs), 2), np.inf), {}
        for k, side in enumerate(("right", "left")):
            Vh = np.asarray(clip.hands[side].vertices, np.float64)[frs]
            for j, sdf in enumerate(self.sdfs):
                L = np.einsum("tvi,tij->tvj", Vh - Ph[:, j, None, :3, 3], Ph[:, j, :3, :3])
                self.h_dist[:, k] = np.minimum(self.h_dist[:, k], sdf(L.reshape(-1, 3)).reshape(L.shape[:2]).min(1))
        self.sk, self.par, self.child = skeleton22(clip.body)
        self.fr = frs
        h_pel, h_obj = clip.body.positions[frs, clip.body.index("pelvis")].mean(0), clip.object_poses[frs, :3, 3]
        self.h_cam, self.h_dirs, self.h_obj_s = (
            camera_for(h_pel, h_obj.mean(0), distance),
            [_side_dir(h_pel, h_obj.mean(0), b) for b in (False, True)],
            _smooth(h_obj),
        )
        self.r_cams, self.r_dirs, self.r_obj_s = [], [], []
        for _, r, _ in self.runs:
            pel, obj = r.q[:, :3].mean(0), r.object_poses[:, :3, 3]
            self.r_cams.append(camera_for(pel, obj.mean(0), distance * 0.8))
            self.r_dirs.append([_side_dir(pel, obj.mean(0), b) for b in (False, True)])
            self.r_obj_s.append(_smooth(obj))
        trees, self.anchors = [cKDTree(np.asarray(p.vertices, np.float64)) for p in clip.parts], {}
        for s, ca in (clip.contacts or {}).items():
            c, act = np.asarray(ca.c, np.float64), np.asarray(ca.active, bool)
            for ft in np.unique(frs):
                if ft < len(act) and act[ft].any():
                    pts = c[ft][act[ft]]
                    local = [(pts - p.poses[ft][:3, 3]) @ p.poses[ft][:3, :3] for p in clip.parts]
                    near = np.argmin(np.stack([t.query(lp)[0] for t, lp in zip(trees, local, strict=True)]), axis=0)
                    for j in np.unique(near):
                        self.anchors.setdefault(int(ft), []).append((s, int(j), local[j][near == j]))

    def _anchor_dots(self, scene, ft: int, part_poses, scale: float) -> None:
        for s, j, pts in self.anchors.get(ft, []):
            T = part_poses[j]
            scene.add_spheres(
                (scale * pts) @ T[:3, :3].T + T[:3, 3], ANCHOR_RADIUS, color=ANCHOR_COLORS[s], subdivisions=1
            )

    def human_scene(self, t: int):
        ft = int(self.fr[t])
        hs = build_hoi_human_scene(self.clip, ft, self.sk, self.par, self.child)
        self._anchor_dots(hs, ft, [p.poses[ft] for p in self.clip.parts], 1.0)
        return hs

    def robot_scene(self, k: int, t: int):
        _, r, _ = self.runs[k]
        color = GATE_COLOR if self.gate[k][t] else HOVER_COLOR if self.hover[k][t] else OBJECT_COLOR
        rs, parts_t = build_hoi_robot_scene(self.clip, r, self.renderers[r.robot], self.dofs[k][t], t, color)
        self._anchor_dots(rs, int(self.fr[t]), parts_t, float(r.object_scale))
        return rs

    def robot_dist(self, k: int, t: int):
        """``[2]`` (m) right / left robot hand to the object at frame ``t`` of run ``k`` (the evaluator's hand samples
        and grids).
        """
        import numpy as np
        from extreme_motion_retargeting.eval.hoi import build_context

        _, r, _ = self.runs[k]
        if r.robot not in self._ctx:
            self._ctx[r.robot] = build_context(r.robot)
        ctx = self._ctx[r.robot]
        mj, d, names = ctx.mj, ctx.mj.data, list(r.joint_names)
        mj.set_qpos(r.q[t, :3], r.q[t, 3:7], r.q[t, 7:][[names.index(n) for n in mj.joint_names]])
        X = (
            np.einsum("nij,nj->ni", d.geom_xmat[ctx.samples_geom].reshape(-1, 3, 3), ctx.samples_local)
            + d.geom_xpos[ctx.samples_geom]
        )
        parts_t = (
            r.part_poses[t]
            if len(r.part_names) == len(self.clip.parts)
            else r.parts_like(r.object_poses[t : t + 1], self.clip, r.frames[t : t + 1])[0]
        )
        s_obj, out = float(r.object_scale), np.full(2, np.inf)
        for side in range(2):
            pts = X[ctx.sample_kind == 1 + side]
            for sdf, T in zip(self.sdfs, parts_t, strict=False):
                out[side] = min(out[side], float(sdf((pts - T[:3, 3]) @ T[:3, :3] / s_obj).min() * s_obj))
        return out

    @staticmethod
    def _label(img, dist):
        from extreme_motion_retargeting.vis.render import draw_text

        txt, h, img = (
            "   ".join(f"{s} {1e3 * v:.0f} mm" for s, v in zip("RL", dist, strict=True)),
            img.shape[0],
            img.copy(),
        )
        img[h - 22 : h] = (255 * 0.92 + img[h - 22 : h] * 0.08).astype(img.dtype)
        return draw_text(img, f"hand to object: {txt}", (6, h - 20), color=(20, 20, 20), font_size=14)

    def frame(self, t: int, width: int | None = None, height: int | None = None, note: str = ""):
        import numpy as np
        from extreme_motion_retargeting.vis.render import compose_panels, look_at

        def close_cam(target, d, dist: float):
            return look_at(target + dist * d, target, (0.0, 0.0, 1.0), 40.0, 0.02)

        W, H = width or self.size[0], height or self.size[1]
        hs, hd, sides = self.human_scene(t), self.h_dist[t], ([0, 1] if self.back else [0])
        rows = {
            "body": [self._label(hs.render(self.h_cam, W, H), hd)],
            **{
                f"close{b}": [self._label(hs.render(close_cam(self.h_obj_s[t], self.h_dirs[b], self.close), W, H), hd)]
                for b in sides
            },
        }
        for k in range(len(self.runs)):
            rs, rd = self.robot_scene(k, t), self.robot_dist(k, t)
            rows["body"].append(self._label(rs.render(self.r_cams[k], W, H), rd))
            for b in sides:
                rows[f"close{b}"].append(
                    self._label(rs.render(close_cam(self.r_obj_s[k][t], self.r_dirs[k][b], self.close * 0.9), W, H), rd)
                )
        titles = [f"human  frame {t}{note}"] + [
            f"{label} ({r.method})" + ("  > 5 mm" if self.gate[k][t] else "") + ("  hover" if self.hover[k][t] else "")
            for k, (label, r, _) in enumerate(self.runs)
        ]
        out = [
            compose_panels(rows["body"], titles),
            compose_panels(rows["close0"], [f"{self.name}  close-up"] + [""] * len(self.runs)),
        ]
        if self.back:
            out.append(compose_panels(rows["close1"], ["close-up, opposite side"] + [""] * len(self.runs)))
        return np.concatenate(out, axis=0)

    def sheet_frames(self, n_even: int) -> list[tuple[int, str]]:
        """Evenly spaced frames, then per run its worst hand-object depth and palm orientation frames."""
        import numpy as np

        picks: dict[int, list[str]] = {int(t): [] for t in np.linspace(0, self.n - 1, n_even).round().astype(int)}
        for label, _, ev in self.runs:
            if ev is not None:
                for key, what, unit in (
                    ("hand_obj", "hand-object depth", "mm"),
                    ("wrist_rot_obj", "palm orientation", "deg"),
                ):
                    best = None
                    for s in ("right", "left"):
                        v, w = ev.get(f"{s}_{key}_max"), ev.get(f"{s}_{key}_worst_frame")
                        if v is not None and w is not None and w < self.n and (best is None or v > best[0]):
                            best = (float(v), int(w), s)
                    if best is not None:
                        picks.setdefault(best[1], []).append(f"{label} worst {what} {best[0]:.1f} {unit} ({best[2]})")
        return [(t, "; ".join(why)) for t, why in sorted(picks.items())]


def render_clip(clip_id: str | None, clip_name: str | None, run_specs: list[str], out_dir: Path, args) -> str:
    """Render one clip in this (worker) process; returns ``(label, seconds, mp4 path or error)``."""
    import numpy as np
    from PIL import Image
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.vis.render import draw_text
    from extreme_motion_retargeting.vis.video import write_mp4

    cmp = ClipComparison(
        clip_id,
        [run_files(s, clip_name) for s in run_specs],
        args.width,
        args.height,
        args.distance,
        args.close,
        not args.single_view,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, msg = time.perf_counter(), []
    if not args.sheet_only:
        idx = list(range(0, cmp.n, args.stride))
        path = write_mp4(out_dir / f"{cmp.name}.mp4", (cmp.frame(t) for t in idx), fps=cmp.runs[0][1].fps / args.stride)
        msg.append(f"{paths.show_path(path)} ({len(idx)} frames, {len(idx) / (time.perf_counter() - t0):.1f} fps)")
    sw, sh, rows = int(args.width * args.sheet_scale), int(args.height * args.sheet_scale), []
    for t, why in cmp.sheet_frames(args.sheet_frames):
        img = cmp.frame(t, sw, sh)
        strip = np.full((22, img.shape[1], 3), 235, np.uint8)
        rows += [
            draw_text(strip, why, (6, 3), color=(160, 0, 0), font_size=14) if why else strip,
            img,
            np.full((6, img.shape[1], 3), 255, np.uint8),
        ]
    sheet = out_dir / f"{cmp.name}_sheet.png"
    Image.fromarray(np.concatenate(rows, axis=0)).save(sheet)
    msg.append(paths.show_path(sheet))
    for s in args.still:
        Image.fromarray(cmp.frame(min(s, cmp.n - 1))).save(out_dir / f"{cmp.name}_f{s:04d}.png")
    return "wrote " + ", ".join(msg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        (
            "--clips",
            dict(
                nargs="+",
                default=None,
                help="clip lists (hoi_small17) and / or clip ids; default: the clip of a single --run FILE.npz",
            ),
        ),
        ("--run", dict(action="append", required=True, metavar="LABEL=DIR|FILE.npz")),
        ("--out", dict(default="hoi/videos/compare", help="output directory (relative to the outputs root)")),
        ("--stride", dict(type=int, default=3, help="render every n-th frame (video fps divided by n)")),
        ("--width", dict(type=int, default=400, help="panel width in pixels")),
        ("--height", dict(type=int, default=340, help="panel height in pixels")),
        ("--distance", dict(type=float, default=2.8, help="whole-body camera distance (m)")),
        ("--close", dict(type=float, default=0.75, help="close-up camera distance (m)")),
        ("--single-view", dict(action="store_true", help="drop the second close-up row (opposite side)")),
        ("--sheet-only", dict(action="store_true", help="contact sheets only, no video")),
        ("--sheet-frames", dict(type=int, default=6, help="evenly spaced frames on the contact sheet")),
        ("--sheet-scale", dict(type=float, default=0.6, help="contact-sheet panel size / video panel size")),
        ("--still", dict(type=int, nargs="*", default=[], help="also save these frames as <clip>_f<frame>.png")),
        (
            "--cores",
            dict(
                default=None,
                help="one fresh process per clip, at most one per core (e.g. 0-3); pinned to its core on Linux",
            ),
        ),
        (
            "--memory-max",
            dict(
                default=None,
                help="Linux only: run each clip's process in a systemd-run --user scope with this MemoryMax (10G)",
            ),
        ),
        ("--overwrite", dict(action="store_true", help="re-render clips whose outputs exist")),
        ("--worker", dict(action="store_true", help=argparse.SUPPRESS)),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args(argv)
    if args.memory_max and sys.platform != "linux":
        ap.error("--memory-max needs systemd-run, which only Linux has")
    import torch

    torch.set_num_threads(1)
    out_dir = resolve(args.out)
    if args.clips is None:
        if len(args.run) and all(resolve(s.partition("=")[2]).suffix == ".npz" for s in args.run):
            print(render_clip(None, None, args.run, out_dir, args))
            return 0
        raise SystemExit("give --clips (a clip list or clip ids) with --run label=DIR")
    from extreme_motion_retargeting.datasets.hoi_clips import expand

    entries, cores = expand(args.clips), parse_cores(args.cores)
    todo = [
        e
        for e in entries
        if args.overwrite
        or not (
            (out_dir / f"{e.name}_sheet.png").is_file() and (args.sheet_only or (out_dir / f"{e.name}.mp4").is_file())
        )
    ]
    if args.worker or (len(cores) <= 1 and not args.memory_max):
        if len(cores) == 1:
            pin_process_to_cores(cores)
        failed = 0
        for e in todo:
            try:
                print(f"{e.name}: " + render_clip(e.id, e.name, args.run, out_dir, args), flush=True)
            except Exception as exc:
                failed += 1
                print(f"{e.name}: FAILED {type(exc).__name__}: {exc}", flush=True)
        return 1 if failed else 0
    keep, skip = [], False
    for a in argv if argv is not None else sys.argv[1:]:
        if a in {"--clips", "--cores"}:
            skip = True
            continue
        if skip and not a.startswith("--"):
            continue
        skip = False
        keep.append(a)
    free, running, failed, queue = list(cores or [None]), [], 0, list(todo)
    while queue or running:
        while queue and free:
            e, c = queue.pop(0), free.pop(0)
            running.append(
                (
                    subprocess.Popen(
                        pinned_command(
                            [
                                sys.executable,
                                str(Path(__file__).resolve()),
                                *keep,
                                "--worker",
                                "--clips",
                                e.id,
                                "--overwrite",
                            ],
                            core=c,
                            memory_max=args.memory_max,
                        )
                    ),
                    c,
                    e,
                )
            )
        time.sleep(0.5)
        for item in list(running):
            proc, c, e = item
            if proc.poll() is not None:
                running.remove(item)
                free.append(c)
                if proc.returncode:
                    failed += 1
                    print(f"{e.name}: worker exit {proc.returncode}", flush=True)
    print(f"{len(todo) - failed} of {len(todo)} clips rendered to {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
