"""Compare HOI results of several methods on the same clips: a video and a contact sheet per clip.

Each frame has one row of whole-body panels (the human, then one panel per ``--run``) and a row of
close-ups whose camera follows the smoothed object position, and a second close-up row from the
opposite side (one side view hides the palm; ``--single-view`` drops it). Under every panel: that
frame's hand-to-object distance per hand (R / L, mm; negative = inside), the human's MANO vertices
and each run's hand samples against the evaluator's object grids (``eval/hoi.py`` ``ObjectSDF``,
cavity filled for open objects, as its distance rows). CPU rasterizer
(:mod:`extreme_motion_retargeting.vis.render`), the panels of ``scripts/visualize/hoi.py``.

Marks, in every panel: the human's contact anchors (``clip.contacts``, active regions) as small dots
on the object (right hand cyan, left hand magenta; carried into each run's object pose through the
nearest object part). In a run's panels the object turns red on the frames where that run breaks
the hand-object gate (a hand deeper than 5 mm in the object: ``<side>_hand_obj_gt5_list`` of the
run's evaluation, ``<run_dir>/eval/<clip>.json`` from ``scripts/eval/hoi.py``; no tint without it),
and yellow on the frames where it breaks the round-two hover rule (a run of more than 5 near frames, the
human hand within 10 mm of the object, with that robot hand farther than 30 mm: ``<side>_hover_break_list``);
the panel title says which.

Contact sheet ``<clip>_sheet.png`` (look at a result without playing a video): ``--sheet-frames``
evenly spaced frames, plus per run the frame of its worst hand-object depth and of its worst palm
orientation error in the object frame (``<side>_hand_obj_worst_frame`` /
``<side>_wrist_rot_obj_worst_frame`` of the evaluation, when present).

``--run label=DIR`` takes ``DIR/<clip>.npz`` (and ``DIR/eval/<clip>.json``); ``--run label=FILE.npz``
one result (one clip only). Paths are relative to the outputs root (absolute paths are accepted at
run time). Outputs go to ``--out`` (a directory, relative to the outputs root): ``<clip>.mp4`` and
``<clip>_sheet.png``.

Examples::

    # one clip, two methods (8 panels render at about 3 frames per second on one core)
    uv run python scripts/visualize/hoi_compare.py --clips grab:s1/cup_drink_1@132-1018 \\
        --run decoupled=hoi/small/decoupled --run hand_first=hoi/small/hand_first --out hoi/videos/compare

    # a clip list, one fresh process per clip on cores 0-3, each in a 10 GB scope (Linux); sheets only
    uv run python scripts/visualize/hoi_compare.py --clips hoi_small17 --run decoupled=hoi/small/decoupled \\
        --run hand_first=hoi/small/hand_first --out hoi/videos/compare_small17 --cores 0-3 --memory-max 10G --sheet-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from extreme_motion_retargeting._platform import pin_process_to_cores, pinned_command

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hoi import HAND_COLOR, HUMAN_COLOR, OBJECT_COLOR, TABLE_COLOR, camera_for  # scripts/visualize/hoi.py

GATE_COLOR = (0.9, 0.12, 0.12)
HOVER_COLOR = (0.95, 0.9, 0.1)  # yellow: the object itself is orange-brown
ANCHOR_COLORS = {"right": (0.0, 0.8, 1.0), "left": (1.0, 0.1, 0.85)}  # not the SHARPA pads' green
ANCHOR_RADIUS = 0.005


def parse_cores(text: str | None) -> list[int]:
    out: list[int] = []
    for part in (text or "").split(","):
        if part:
            a, _, b = part.partition("-")
            out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def resolve(p: str | Path) -> Path:
    from extreme_motion_retargeting import paths

    path = Path(p)
    return path if path.is_absolute() else paths.OUTPUTS_DIR / path


def run_files(spec: str, clip_name: str | None) -> tuple[str, Path, Path | None]:
    """``label=DIR`` / ``label=FILE.npz`` -> (label, result, evaluation json or None)."""
    label, _, p = spec.partition("=")
    if not p:
        raise SystemExit(f"--run {spec!r}: expected label=path")
    path = resolve(p)
    if path.suffix == ".npz":
        res, ev = path, path.parent / "eval" / f"{path.stem}.json"
    else:
        if clip_name is None:
            raise SystemExit(f"--run {spec!r} is a directory: give --clips")
        res, ev = path / f"{clip_name}.npz", path / "eval" / f"{clip_name}.json"
    return label, res, (ev if ev.is_file() else None)


def _smooth(x: np.ndarray, k: int = 15) -> np.ndarray:
    ker = np.ones(k) / k
    pad = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], ker, mode="valid") for i in range(x.shape[1])], 1)


def _side_dir(pelvis: np.ndarray, obj: np.ndarray, back: bool) -> np.ndarray:
    """Close-up view direction: from the side of the pelvis-to-object line (``back``: the other side)."""
    f = obj[:2] - pelvis[:2]
    f = f / max(np.linalg.norm(f), 1e-6)
    f3 = np.array([f[0], f[1], 0.0])
    n = np.cross([0.0, 0.0, 1.0], f3) * (-1.0 if back else 1.0)
    d = -0.35 * f3 + 0.95 * n + np.array([0.0, 0.0, 0.35])
    return d / np.linalg.norm(d)


class ClipComparison:
    """The human and the runs of one clip, rendered frame by frame."""

    def __init__(self, clip_id: str | None, runs: list[tuple[str, Path, Path | None]], width: int, height: int,
                 distance: float, close: float, back: bool):
        from scipy.spatial import cKDTree

        from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
        from extreme_motion_retargeting.tasks.hoi import HOIResult
        from extreme_motion_retargeting.vis.robot import RobotRenderer

        self.runs = []
        for label, res_path, ev_path in runs:
            if not res_path.is_file():
                raise FileNotFoundError(f"{label}: no result {res_path.name}")
            ev = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path is not None else None
            self.runs.append((label, HOIResult.load(res_path), ev))
        r0 = self.runs[0][1]
        cid = clip_id or r0.meta.get("input", {}).get("clip_id") or r0.clip
        self.clip = clip = load_hoi_clip(cid, max_frames=r0.meta.get("max_frames"))
        for label, r, _ in self.runs:
            if not np.array_equal(np.asarray(r.frames), np.asarray(r0.frames)):
                raise ValueError(f"{label}: other frames than {self.runs[0][0]} on {r0.clip}")
        self.name, self.n = r0.clip, min(r.num_frames for _, r, _ in self.runs)
        self.size, self.distance, self.close, self.back = (width, height), distance, close, back
        self.renderers: dict[str, object] = {}
        for _, r, _ in self.runs:
            if r.robot not in self.renderers:
                self.renderers[r.robot] = RobotRenderer(r.robot, width, height, view="visual")
        self.dofs = [r.joints(list(self.renderers[r.robot].model.joint_names)) for _, r, _ in self.runs]
        # per run: [n] bool, a hand deeper than 5 mm / a hand in a breaking hover run (the run's evaluation)
        self.gate, self.hover = [], []
        for _, _r, ev in self.runs:
            for key, dst in (("hand_obj_gt5_list", self.gate), ("hover_break_list", self.hover)):
                g = np.zeros(self.n, dtype=bool)
                for s in ("right", "left"):
                    idx = np.asarray((ev or {}).get(f"{s}_{key}") or [], dtype=np.int64)
                    g[idx[idx < self.n]] = True
                dst.append(g)
        # hand-to-object distances (m): the evaluator's grids; the human's for every frame, a run's per frame
        from extreme_motion_retargeting.eval.hoi import ObjectSDF

        cav = bool(clip.meta.get("object_open_cavity", False))
        self.sdfs = [ObjectSDF.build(p.vertices, p.faces, cav, label=f"{clip.meta.get('object', 'object')}_{p.name}")
                     for p in clip.parts]
        frs = np.asarray(r0.frames, dtype=np.int64)
        Ph = clip.part_poses()[frs]
        self.h_dist = np.full((len(frs), 2), np.inf)
        for k, side in enumerate(("right", "left")):
            Vh = np.asarray(clip.hands[side].vertices, np.float64)[frs]
            for j, sdf in enumerate(self.sdfs):
                L = np.einsum("tvi,tij->tvj", Vh - Ph[:, j, None, :3, 3], Ph[:, j, :3, :3])
                self.h_dist[:, k] = np.minimum(self.h_dist[:, k], sdf(L.reshape(-1, 3)).reshape(L.shape[:2]).min(1))
        self._ctx: dict[str, object] = {}
        body = clip.body
        sk = body.indices(list(body.joint_names[:22]))
        lookup = {int(j): k for k, j in enumerate(sk)}
        self.sk, self.par = sk, np.array([lookup.get(int(p), -1) for p in body.parents[sk]])
        self.child = np.flatnonzero(self.par >= 0)
        fr = self.fr = np.asarray(r0.frames, dtype=np.int64)
        h_pel = body.positions[fr, body.index("pelvis")].mean(0)
        h_obj = clip.object_poses[fr, :3, 3]
        self.h_cam = camera_for(h_pel, h_obj.mean(0), distance)
        self.h_dirs = [_side_dir(h_pel, h_obj.mean(0), b) for b in (False, True)]
        self.h_obj_s = _smooth(h_obj)
        self.r_cams, self.r_dirs, self.r_obj_s = [], [], []
        for _, r, _ in self.runs:
            pel, obj = r.q[:, :3].mean(0), r.object_poses[:, :3, 3]
            self.r_cams.append(camera_for(pel, obj.mean(0), distance * 0.8))
            self.r_dirs.append([_side_dir(pel, obj.mean(0), b) for b in (False, True)])
            self.r_obj_s.append(_smooth(obj))
        # human anchors in the frame of their nearest part: [clip frames] -> list of (side, part, points)
        trees = [cKDTree(np.asarray(p.vertices, np.float64)) for p in clip.parts]
        self.anchors: dict[int, list[tuple[str, int, np.ndarray]]] = {}
        for s, ca in (clip.contacts or {}).items():
            c, act = np.asarray(ca.c, np.float64), np.asarray(ca.active, bool)
            for ft in np.unique(fr):
                if ft >= len(act) or not act[ft].any():
                    continue
                pts = c[ft][act[ft]]
                local = [(pts - p.poses[ft][:3, 3]) @ p.poses[ft][:3, :3] for p in clip.parts]
                near = np.argmin(np.stack([t.query(lp)[0] for t, lp in zip(trees, local, strict=True)]), axis=0)
                for j in np.unique(near):
                    self.anchors.setdefault(int(ft), []).append((s, int(j), local[j][near == j]))

    # ------------------------------------------------------------------ scenes
    @staticmethod
    def _rigid(scene, verts, faces, T, scale, color):
        scene.add_mesh((scale * verts) @ T[:3, :3].T + T[:3, 3], faces, color=color, smooth=False)

    def _anchor_dots(self, scene, ft: int, part_poses, scale: float) -> None:
        for s, j, pts in self.anchors.get(ft, []):
            T = part_poses[j]
            scene.add_spheres((scale * pts) @ T[:3, :3].T + T[:3, 3], ANCHOR_RADIUS, color=ANCHOR_COLORS[s],
                              subdivisions=1)

    def human_scene(self, t: int):
        from extreme_motion_retargeting.vis.render import Scene
        from extreme_motion_retargeting.vis.robot import _floor

        clip, ft = self.clip, int(self.fr[t])
        hs = Scene(background=(1.0, 1.0, 1.0))
        fv, ff, fc = _floor(clip.body.positions[ft, 0])
        hs.add_mesh(fv, ff, vertex_colors=fc, smooth=False)
        pts = clip.body.positions[ft, self.sk]
        hs.add_segments(pts[self.par[self.child]], pts[self.child], radius=0.012, color=HUMAN_COLOR)
        hs.add_spheres(pts, 0.02, color=HUMAN_COLOR, subdivisions=1)
        for side in ("right", "left"):
            h = clip.hands[side]
            hs.add_mesh(h.vertices[ft], np.ascontiguousarray(h.faces), color=HAND_COLOR)
        for part in clip.parts:
            self._rigid(hs, part.vertices, part.faces, part.poses[ft], 1.0, OBJECT_COLOR)
        if clip.table_vertices is not None:
            self._rigid(hs, clip.table_vertices, clip.table_faces, clip.table_poses[ft], 1.0, TABLE_COLOR)
        self._anchor_dots(hs, ft, [p.poses[ft] for p in clip.parts], 1.0)
        return hs

    def robot_scene(self, k: int, t: int):
        from extreme_motion_retargeting.vis.render import Scene
        from extreme_motion_retargeting.vis.robot import _floor

        clip, (_, r, _) = self.clip, self.runs[k]
        rend = self.renderers[r.robot]
        rend.model.set_qpos(r.q[t, :3], r.q[t, 3:7], self.dofs[k][t])
        rs = Scene(background=(1.0, 1.0, 1.0))
        fv, ff, fc = _floor(r.q[t, :3])
        rs.add_mesh(fv, ff, vertex_colors=fc, smooth=False)
        for (_, _, f), v, c in zip(rend.geoms, rend.geom_vertices(), rend.colors, strict=True):
            rs.add_mesh(v, f, color=c, smooth=False)
        parts_t = r.part_poses[t] if len(r.part_names) == len(clip.parts) else \
            r.parts_like(r.object_poses[t:t + 1], clip, r.frames[t:t + 1])[0]
        color = GATE_COLOR if self.gate[k][t] else HOVER_COLOR if self.hover[k][t] else OBJECT_COLOR
        for part, Tp in zip(clip.parts, parts_t, strict=False):
            self._rigid(rs, part.vertices, part.faces, Tp, r.object_scale, color)
        if clip.table_vertices is not None and r.table_poses is not None:
            self._rigid(rs, clip.table_vertices, clip.table_faces, r.table_poses[t], r.table_scale, TABLE_COLOR)
        self._anchor_dots(rs, int(self.fr[t]), parts_t, float(r.object_scale))
        return rs

    def robot_dist(self, k: int, t: int) -> np.ndarray:
        """``[2]`` (m) right / left robot hand to the object at frame ``t`` of run ``k`` (the evaluator's
        hand samples and grids)."""
        from extreme_motion_retargeting.eval.hoi import build_context

        _, r, _ = self.runs[k]
        if r.robot not in self._ctx:
            self._ctx[r.robot] = build_context(r.robot)
        ctx = self._ctx[r.robot]
        mj, d = ctx.mj, ctx.mj.data
        names = list(r.joint_names)
        mj.set_qpos(r.q[t, :3], r.q[t, 3:7], r.q[t, 7:][[names.index(n) for n in mj.joint_names]])
        gid, loc, kind = ctx.samples_geom, ctx.samples_local, ctx.sample_kind
        X = np.einsum("nij,nj->ni", d.geom_xmat[gid].reshape(-1, 3, 3), loc) + d.geom_xpos[gid]
        parts_t = r.part_poses[t] if len(r.part_names) == len(self.clip.parts) else \
            r.parts_like(r.object_poses[t:t + 1], self.clip, r.frames[t:t + 1])[0]
        s_obj = float(r.object_scale)
        out = np.full(2, np.inf)
        for side in range(2):
            pts = X[kind == 1 + side]
            for sdf, T in zip(self.sdfs, parts_t, strict=False):
                out[side] = min(out[side], float(sdf((pts - T[:3, 3]) @ T[:3, :3] / s_obj).min() * s_obj))
        return out

    @staticmethod
    def _label(img: np.ndarray, dist: np.ndarray) -> np.ndarray:
        from extreme_motion_retargeting.vis.render import draw_text

        txt = "   ".join(f"{s} {1e3 * v:.0f} mm" for s, v in zip("RL", dist, strict=True))
        h = img.shape[0]
        img = img.copy()
        img[h - 22:h] = (255 * 0.92 + img[h - 22:h] * 0.08).astype(img.dtype)
        return draw_text(img, f"hand to object: {txt}", (6, h - 20), color=(20, 20, 20), font_size=14)

    # ------------------------------------------------------------------ frames
    def frame(self, t: int, width: int | None = None, height: int | None = None, note: str = "") -> np.ndarray:
        from extreme_motion_retargeting.vis.render import compose_panels, look_at

        W, H = width or self.size[0], height or self.size[1]

        def close_cam(target, d, dist):
            return look_at(target + dist * d, target, (0.0, 0.0, 1.0), 40.0, 0.02)

        hs = self.human_scene(t)
        sides = [0, 1] if self.back else [0]
        lab = self._label
        hd = self.h_dist[t]
        rows = {"body": [lab(hs.render(self.h_cam, W, H), hd)]}
        for b in sides:
            rows[f"close{b}"] = [lab(hs.render(close_cam(self.h_obj_s[t], self.h_dirs[b], self.close), W, H), hd)]
        for k in range(len(self.runs)):
            rs = self.robot_scene(k, t)
            rd = self.robot_dist(k, t)
            rows["body"].append(lab(rs.render(self.r_cams[k], W, H), rd))
            for b in sides:
                rows[f"close{b}"].append(lab(rs.render(close_cam(self.r_obj_s[k][t], self.r_dirs[k][b], self.close * 0.9),
                                                       W, H), rd))
        titles = [f"human  frame {t}{note}"] + [
            f"{label} ({r.method})" + ("  > 5 mm" if self.gate[k][t] else "") + ("  hover" if self.hover[k][t] else "")
            for k, (label, r, _) in enumerate(self.runs)]
        out = [compose_panels(rows["body"], titles)]
        out.append(compose_panels(rows["close0"], [f"{self.name}  close-up"] + [""] * len(self.runs)))
        if self.back:
            out.append(compose_panels(rows["close1"], ["close-up, opposite side"] + [""] * len(self.runs)))
        return np.concatenate(out, axis=0)

    def sheet_frames(self, n_even: int) -> list[tuple[int, str]]:
        """Evenly spaced frames, then per run its worst hand-object depth and palm orientation frames."""
        picks: dict[int, list[str]] = {}
        for t in np.linspace(0, self.n - 1, n_even).round().astype(int):
            picks.setdefault(int(t), [])
        for label, _, ev in self.runs:
            if ev is None:
                continue
            for key, what, unit in (("hand_obj", "hand-object depth", "mm"), ("wrist_rot_obj", "palm orientation", "deg")):
                best = None
                for s in ("right", "left"):
                    v, w = ev.get(f"{s}_{key}_max"), ev.get(f"{s}_{key}_worst_frame")
                    if v is not None and w is not None and w < self.n and (best is None or v > best[0]):
                        best = (float(v), int(w), s)
                if best is not None:
                    picks.setdefault(best[1], []).append(f"{label} worst {what} {best[0]:.1f} {unit} ({best[2]})")
        return [(t, "; ".join(why)) for t, why in sorted(picks.items())]


def render_clip(clip_id: str | None, clip_name: str | None, run_specs: list[str], out_dir: Path, args) -> str:
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.vis.render import draw_text
    from extreme_motion_retargeting.vis.video import write_mp4

    runs = [run_files(s, clip_name) for s in run_specs]
    cmp = ClipComparison(clip_id, runs, args.width, args.height, args.distance, args.close, not args.single_view)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, msg = time.perf_counter(), []
    if not args.sheet_only:
        idx = list(range(0, cmp.n, args.stride))
        path = write_mp4(out_dir / f"{cmp.name}.mp4", (cmp.frame(t) for t in idx), fps=cmp.runs[0][1].fps / args.stride)
        msg.append(f"{paths.show_path(path)} ({len(idx)} frames, {len(idx) / (time.perf_counter() - t0):.1f} fps)")
    from PIL import Image

    sw, sh = int(args.width * args.sheet_scale), int(args.height * args.sheet_scale)
    rows = []
    for t, why in cmp.sheet_frames(args.sheet_frames):
        img = cmp.frame(t, sw, sh)
        strip = np.full((22, img.shape[1], 3), 235, np.uint8)
        if why:
            strip = draw_text(strip, why, (6, 3), color=(160, 0, 0), font_size=14)
        rows += [strip, img, np.full((6, img.shape[1], 3), 255, np.uint8)]
    sheet = out_dir / f"{cmp.name}_sheet.png"
    Image.fromarray(np.concatenate(rows, axis=0)).save(sheet)
    msg.append(paths.show_path(sheet))
    for s in args.still:
        Image.fromarray(cmp.frame(min(s, cmp.n - 1))).save(out_dir / f"{cmp.name}_f{s:04d}.png")
    return "wrote " + ", ".join(msg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=None,
                    help="clip lists (hoi_small17) and / or clip ids; default: the clip of a single --run FILE.npz")
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=DIR|FILE.npz")
    ap.add_argument("--out", default="hoi/videos/compare", help="output directory (relative to the outputs root)")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--height", type=int, default=340)
    ap.add_argument("--distance", type=float, default=2.8, help="whole-body camera distance (m)")
    ap.add_argument("--close", type=float, default=0.75, help="close-up camera distance (m)")
    ap.add_argument("--single-view", action="store_true", help="drop the second close-up row (opposite side)")
    ap.add_argument("--sheet-only", action="store_true", help="contact sheets only, no video")
    ap.add_argument("--sheet-frames", type=int, default=6, help="evenly spaced frames on the contact sheet")
    ap.add_argument("--sheet-scale", type=float, default=0.6, help="contact-sheet panel size / video panel size")
    ap.add_argument("--still", type=int, nargs="*", default=[], help="also save these frames as <clip>_f<frame>.png")
    ap.add_argument("--cores", default=None, help="one fresh process per clip, at most one per core (e.g. 0-3); "
                                                  "pinned to its core on Linux")
    ap.add_argument("--memory-max", default=None, help="Linux only: run each clip's process in a systemd-run --user "
                                                       "scope with this MemoryMax (10G)")
    ap.add_argument("--overwrite", action="store_true", help="re-render clips whose outputs exist")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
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

    entries = expand(args.clips)
    def done(e) -> bool:
        return (out_dir / f"{e.name}_sheet.png").is_file() and (
            args.sheet_only or (out_dir / f"{e.name}.mp4").is_file())

    todo = [e for e in entries if args.overwrite or not done(e)]
    cores = parse_cores(args.cores)
    if args.worker or len(cores) <= 1 and not args.memory_max:
        if len(cores) == 1:
            pin_process_to_cores(cores)
        failed = 0
        for e in todo:
            try:
                print(f"{e.name}: " + render_clip(e.id, e.name, args.run, out_dir, args), flush=True)
            except Exception as exc:  # noqa: BLE001  (a missing result must not stop the batch)
                failed += 1
                print(f"{e.name}: FAILED {type(exc).__name__}: {exc}", flush=True)
        return 1 if failed else 0
    # one fresh process per clip, at most one per core (each in its own memory scope with --memory-max)
    base = [a for a in (argv if argv is not None else sys.argv[1:])]
    strip = {"--clips", "--cores"}
    keep, skip = [], False
    for a in base:
        if a in strip:
            skip = True
            continue
        if skip and not a.startswith("--"):
            continue
        skip = False
        keep.append(a)
    free, running, failed = list(cores or [None]), [], 0
    queue = list(todo)
    while queue or running:
        while queue and free:
            e, c = queue.pop(0), free.pop(0)
            cmd = [sys.executable, str(Path(__file__).resolve()), *keep, "--worker", "--clips", e.id, "--overwrite"]
            running.append((subprocess.Popen(pinned_command(cmd, core=c, memory_max=args.memory_max)), c, e))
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
