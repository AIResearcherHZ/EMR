"""Hand-object penetration correction of a MANO demonstration.

Captured hand meshes sink into the object: the GRAB hand lies about 5 mm inside it at the median.
Contact anchors extracted from such a hand inherit the error, because the App. I proximity rule
counts every vertex inside the object as contacting. On a sunken finger, that also takes in its
side and back vertices. The centre of pressure then drifts off the pad and the push direction
tilts sideways: 30% of the GRAB benchmark anchors lie more than 2 mm inside the object, and 15%
of the push directions are more than 60 deg off the object's normal.

:func:`fix_penetration` re-poses the hand slightly so that no vertex sinks deeper than
``tolerance_m``. It optimises per-frame offsets of the MANO wrist rotation, the 45 finger-pose
values and the translation (Adam, all frames of the clip at once). The objective has four terms:

* the squared depth beyond the tolerance, from a signed-distance grid of the object (true mesh);
* keeping vertices that were inside or within ``keep_m`` of the surface within ``keep_m`` of it,
  so the contact stays;
* a quadratic pull of the offsets toward zero;
* a second-difference smoothness term over time.

:func:`fixed_episode` returns a copy of a GRAB episode with the corrected hand. The episode must
come from :func:`extreme_motion_retargeting.datasets.grab.load_grab_sequence`, which keeps the
MANO inputs. Anchors extracted from the corrected episode, through the same contact pipeline,
are the solver's input; the benchmark still grades against the original anchors.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np


INSIDE_CHUNK = 100_000  # grid points per inside test of ObjectSDFGrid.build


@dataclass(frozen=True)
class PenetrationFixSettings:
    """Settings of :func:`fix_penetration` (lengths in meters)."""

    tolerance_m: float = 0.001  # depth allowed without cost
    keep_m: float = 0.002  # vertices that were in contact stay within this of the surface
    w_pen: float = 10.0  # per mm^2 of depth beyond the tolerance, summed over vertices
    w_keep: float = 0.3  # per mm^2 of separation beyond keep_m, summed over the contact vertices
    w_rot: float = 100.0  # per rad^2 of wrist-rotation and finger-pose offset
    w_transl: float = 0.01  # per mm^2 of translation offset
    w_smooth: float = 10.0  # per (rad or mm)^2 of second difference of the offsets over time
    iters: int = 300
    lr: float = 0.01  # Adam step (rad and mm)
    grid_m: float = 0.002  # signed-distance grid spacing
    grid_margin_m: float = 0.03
    surface_samples: int = 400000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- signed distance grid
_GRID_MEMO = None  # EMR_FAST_PREP: grids read from the disk cache, by path


@dataclass
class ObjectSDFGrid:
    """Signed distance (m, negative inside) of an object on a regular grid in its own frame."""

    origin: np.ndarray  # [3]
    spacing: float
    values: np.ndarray  # [Nx, Ny, Nz]

    @classmethod
    def build(cls, mesh: Any, spacing: float = 0.002, margin: float = 0.03,
              surface_samples: int = 400000) -> "ObjectSDFGrid":
        import trimesh
        from scipy.spatial import cKDTree

        from extreme_motion_retargeting.geometry.mesh import points_inside_mesh

        lo, hi = mesh.bounds[0] - margin, mesh.bounds[1] + margin
        axes = [np.arange(lo[i], hi[i] + spacing, spacing) for i in range(3)]
        G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        pts, _ = trimesh.sample.sample_surface(mesh, surface_samples, seed=0)
        dist, _ = cKDTree(pts).query(G)
        inside = np.zeros(len(G), bool)
        band = np.flatnonzero(dist < margin)
        # In chunks: the inside test of a few million grid points against a scanned mesh (OakInk2:
        # 100k+ faces) in one call takes more than 10 GB.
        for a in range(0, len(band), INSIDE_CHUNK):
            part = band[a : a + INSIDE_CHUNK]
            inside[part] = points_inside_mesh(G[part], mesh)
        vals = np.where(inside, -dist, dist).reshape([len(a) for a in axes])
        return cls(origin=lo.astype(np.float64), spacing=float(spacing), values=vals.astype(np.float32))

    def union(self, signed_distance: Any) -> "ObjectSDFGrid":
        """This grid united with another solid, given by its signed distance ``f(points [N, 3]) -> [N]``
        (m, object frame): the smaller of the two values at every node."""
        axes = [self.origin[i] + self.spacing * np.arange(n) for i, n in enumerate(self.values.shape)]
        G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        other = np.asarray(signed_distance(G), np.float32).reshape(self.values.shape)
        return type(self)(origin=self.origin, spacing=self.spacing, values=np.minimum(self.values, other))

    @classmethod
    def cached(cls, mesh: Any, cache_dir: Path | None, **kw: Any) -> "ObjectSDFGrid":
        if cache_dir is None:
            return cls.build(mesh, **kw)
        h = hashlib.sha1()
        h.update(np.ascontiguousarray(np.asarray(mesh.vertices, np.float64)).tobytes())
        h.update(np.ascontiguousarray(np.asarray(mesh.faces, np.int64)).tobytes())
        h.update(repr(sorted(kw.items())).encode())
        path = Path(cache_dir) / f"sdf_{h.hexdigest()[:20]}.npz"
        from extreme_motion_retargeting.prep import fast_prep

        if fast_prep():  # one read per object and process (EMR_FAST_PREP; the same arrays)
            global _GRID_MEMO
            if _GRID_MEMO is None:
                from extreme_motion_retargeting.prep import Memo

                _GRID_MEMO = Memo(limit=8)
            if path.is_file():
                return _GRID_MEMO.get(str(path.resolve()), lambda: cls._read(path))
        if path.is_file():
            return cls._read(path)
        if fast_prep():  # workers that meet the same new object build its grid once
            from extreme_motion_retargeting.prep import build_lock

            with build_lock(path):
                if path.is_file():
                    return cls._read(path)
                return cls._build_store(mesh, path, kw)
        return cls._build_store(mesh, path, kw)

    @classmethod
    def _build_store(cls, mesh: Any, path: Path, kw: dict) -> "ObjectSDFGrid":
        grid = cls.build(mesh, **kw)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + f".tmp{np.random.randint(1 << 30)}.npz")
        np.savez_compressed(tmp, origin=grid.origin, spacing=grid.spacing, values=grid.values)
        tmp.replace(path)
        return grid

    @classmethod
    def _read(cls, path: Path) -> "ObjectSDFGrid":
        with np.load(path) as z:
            return cls(origin=z["origin"], spacing=float(z["spacing"]), values=z["values"])

    def torch_sampler(self, dtype: Any):
        """``f(points [..., 3]) -> sdf [...]`` (torch, trilinear; far outside the grid: clamped)."""
        import torch

        vals = torch.as_tensor(self.values, dtype=dtype)
        origin = torch.as_tensor(self.origin, dtype=dtype)
        n = torch.as_tensor(self.values.shape, dtype=dtype)
        sx, sy, sz = self.values.shape

        def f(p):
            g = (p - origin) / self.spacing
            g = torch.minimum(torch.clamp(g, min=0.0), n - 1.0001)
            i0 = torch.floor(g).long()
            w = g - i0.to(dtype)
            x0, y0, z0 = i0[..., 0], i0[..., 1], i0[..., 2]
            out = 0.0
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        c = vals[x0 + dx, y0 + dy, z0 + dz]
                        wx = w[..., 0] if dx else 1 - w[..., 0]
                        wy = w[..., 1] if dy else 1 - w[..., 1]
                        wz = w[..., 2] if dz else 1 - w[..., 2]
                        out = out + c * wx * wy * wz
            return out

        return f


# --------------------------------------------------------------------------- correction
def fix_penetration(mano_inputs: dict, object_poses: np.ndarray, sdf: ObjectSDFGrid,
                    settings: PenetrationFixSettings | None = None) -> tuple[dict, dict]:
    """Corrected MANO inputs (same keys as ``mano_inputs``) and a report.

    ``mano_inputs``: ``adapter`` (:class:`extreme_motion_retargeting.human.mano.ManoAdapter`),
    ``global_orient [T, 3]``, ``hand_pose [T, 45]``, ``transl [T, 3]``. ``object_poses
    [T, 4, 4]`` is object to world.
    """
    import torch

    st = settings or PenetrationFixSettings()
    t0 = time.perf_counter()
    model = mano_inputs["adapter"].model
    dtype = getattr(model, "shapedirs", torch.zeros(1)).dtype
    go = torch.as_tensor(np.asarray(mano_inputs["global_orient"], np.float64), dtype=dtype)
    hp = torch.as_tensor(np.asarray(mano_inputs["hand_pose"], np.float64).reshape(len(go), -1), dtype=dtype)
    tr = torch.as_tensor(np.asarray(mano_inputs["transl"], np.float64), dtype=dtype)
    T = len(go)
    nb = int(getattr(model, "num_betas", 10))
    betas = torch.zeros(T, nb, dtype=dtype)
    P = np.asarray(object_poses, np.float64)
    Rt = torch.as_tensor(P[:, :3, :3], dtype=dtype)  # object -> world rotation
    to = torch.as_tensor(P[:, :3, 3], dtype=dtype)
    f_sdf = sdf.torch_sampler(dtype)

    def verts(d_go, d_hp, d_tr_mm):
        out = model(betas=betas, global_orient=go + d_go, hand_pose=hp + d_hp, transl=tr + d_tr_mm / 1000.0)
        v = out.vertices  # [T, V, 3] world
        return torch.einsum("tij,tvi->tvj", Rt, v - to[:, None])  # object frame

    with torch.no_grad():
        sd0 = f_sdf(verts(torch.zeros_like(go), torch.zeros_like(hp), torch.zeros_like(tr))) * 1000.0
    keep_mask = (sd0 <= st.keep_m * 1000.0).to(dtype)
    d_go = torch.zeros_like(go, requires_grad=True)
    d_hp = torch.zeros_like(hp, requires_grad=True)
    d_tr = torch.zeros_like(tr, requires_grad=True)
    opt = torch.optim.Adam([d_go, d_hp, d_tr], lr=st.lr)
    tol, keep = st.tolerance_m * 1000.0, st.keep_m * 1000.0

    def d2(x):
        return x[2:] - 2 * x[1:-1] + x[:-2] if len(x) > 2 else x[:0]

    for _ in range(int(st.iters)):
        opt.zero_grad()
        sd = f_sdf(verts(d_go, d_hp, d_tr)) * 1000.0
        pen = torch.relu(-sd - tol)
        sep = torch.relu(sd - keep) * keep_mask
        loss = (st.w_pen * (pen ** 2).sum() + st.w_keep * (sep ** 2).sum()
                + st.w_rot * ((d_go ** 2).sum() + (d_hp ** 2).sum()) + st.w_transl * (d_tr ** 2).sum()
                + st.w_smooth * ((d2(d_go) ** 2).sum() + (d2(d_hp) ** 2).sum() + (d2(d_tr) ** 2).sum())) / T
        loss.backward()
        opt.step()
    with torch.no_grad():
        sd = f_sdf(verts(d_go, d_hp, d_tr)) * 1000.0
    dep0, dep1 = (-sd0).clamp(min=0).amax(1).numpy(), (-sd).clamp(min=0).amax(1).numpy()
    report = {
        "frames": T, "seconds": time.perf_counter() - t0,
        "max_depth_mm_median_before": float(np.median(dep0)), "max_depth_mm_median_after": float(np.median(dep1)),
        "max_depth_mm_p95_before": float(np.percentile(dep0, 95)), "max_depth_mm_p95_after": float(np.percentile(dep1, 95)),
        "rotation_offset_deg_median": float(np.degrees(np.median(d_go.detach().norm(dim=1).numpy()))),
        "finger_offset_deg_median": float(np.degrees(np.median(d_hp.detach().abs().amax(1).numpy()))),
        "translation_offset_mm_median": float(np.median(d_tr.detach().norm(dim=1).numpy())),
    }
    out = dict(mano_inputs)
    out.update(global_orient=(go + d_go).detach().double().numpy(), hand_pose=(hp + d_hp).detach().double().numpy(),
               transl=(tr + d_tr / 1000.0).detach().double().numpy())
    return out, report


def fixed_episode(episode: Any, settings: PenetrationFixSettings | None = None,
                  cache_dir: Path | None = None) -> tuple[Any, dict]:
    """Copy of a GRAB episode whose hand is corrected by :func:`fix_penetration`."""
    st = settings or PenetrationFixSettings()
    mi = getattr(episode, "mano_inputs", None)
    if mi is None:
        raise ValueError("the episode keeps no MANO inputs (load it with datasets.grab.load_grab_sequence)")
    sdf = ObjectSDFGrid.cached(episode.object_mesh, cache_dir, spacing=st.grid_m, margin=st.grid_margin_m,
                               surface_samples=st.surface_samples)
    fixed, report = fix_penetration(mi, episode.object_poses, sdf, st)
    hand = mi["adapter"].sequence(fixed["global_orient"], fixed["hand_pose"], transl=fixed["transl"],
                                  fps=episode.hand.fps, meta={**episode.hand.meta, "penetration_fix": st.to_dict()})
    meta = {**episode.meta, "penetration_fix": {**st.to_dict(), **report}}
    return replace(episode, hand=hand, meta=meta, mano_inputs=fixed), report


__all__ = ["ObjectSDFGrid", "PenetrationFixSettings", "fix_penetration", "fixed_episode"]
