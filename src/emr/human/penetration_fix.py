"""Hand-object penetration correction of a MANO demonstration."""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

INSIDE_CHUNK, _GRID_MEMO = 100_000, None


@dataclass(frozen=True)
class PenetrationFixSettings:
    """Settings of :func:`fix_penetration` (lengths in meters)."""

    tolerance_m: float = 0.001
    keep_m: float = 0.002
    w_pen: float = 10.0
    w_keep: float = 0.3
    w_rot: float = 100.0
    w_transl: float = 0.01
    w_smooth: float = 10.0
    iters: int = 300
    lr: float = 0.01
    grid_m: float = 0.002
    grid_margin_m: float = 0.03
    surface_samples: int = 400000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ObjectSDFGrid:
    """Signed distance (m, negative inside) of an object on a regular grid in its own frame."""

    origin: np.ndarray
    spacing: float
    values: np.ndarray

    def reflect_x(self) -> ObjectSDFGrid:
        """The grid of the mesh mirrored across x = 0 (for left hands mirrored into right-hand form)."""
        return type(self)(
            origin=np.array(
                [-(self.origin[0] + (self.values.shape[0] - 1) * self.spacing), self.origin[1], self.origin[2]],
                dtype=np.float64,
            ),
            spacing=self.spacing,
            values=np.ascontiguousarray(self.values[::-1, :, :]),
        )

    @classmethod
    def build(
        cls, mesh: Any, spacing: float = 0.002, margin: float = 0.03, surface_samples: int = 400000
    ) -> ObjectSDFGrid:
        if (src := getattr(mesh, "_emr_mirror_of", None)) is not None:
            return cls.build(src, spacing=spacing, margin=margin, surface_samples=surface_samples).reflect_x()
        import trimesh
        from scipy import ndimage
        from scipy.spatial import cKDTree

        from emr.geometry.mesh import (
            points_inside_mesh,
            surface_cover_set,
            voxel_downsample_indices,
            watertight_bodies,
        )

        spacing = float(spacing)
        lo, hi = (
            np.asarray(mesh.bounds[0], dtype=np.float64) - margin,
            np.asarray(mesh.bounds[1], dtype=np.float64) + margin,
        )
        axes = [np.arange(lo[i], hi[i] + spacing, spacing, dtype=np.float64) for i in range(3)]
        shape = tuple(len(a) for a in axes)
        cover, _ = surface_cover_set(mesh.vertices, mesh.faces, max_edge=max(spacing, 1.5e-3))
        n_samp = min(int(surface_samples), 150_000) if len(cover) < 80_000 else 0
        pts = (
            cover
            if n_samp == 0
            else np.vstack(
                [cover, np.asarray(trimesh.sample.sample_surface(mesh, n_samp, seed=0)[0], dtype=np.float64)]
            )
        )
        pts = pts[voxel_downsample_indices(pts, 0.4 * spacing)]
        ijk, occ = (
            np.clip(np.rint((pts - lo) / spacing).astype(np.int64), 0, np.asarray(shape) - 1),
            np.zeros(shape, dtype=bool),
        )
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        dist, tree = ndimage.distance_transform_edt(~occ) * spacing, cKDTree(pts)
        coords = lambda flat_idx: np.column_stack([axes[k][u] for k, u in enumerate(np.unravel_index(flat_idx, shape))])  # noqa: E731

        def _subgrid(s: int, sel: np.ndarray, fn: Any) -> np.ndarray:
            ix, iy, iz = np.unravel_index(sel, shape)
            cs = tuple((n - 1) // s + 2 for n in shape)
            need, bx, by, bz, fx, fy, fz = (
                np.zeros(cs, dtype=bool),
                ix // s,
                iy // s,
                iz // s,
                (ix % s) / s,
                (iy % s) / s,
                (iz % s) / s,
            )
            weights = [
                ((fx if dx else 1.0 - fx) * (fy if dy else 1.0 - fy) * (fz if dz else 1.0 - fz), dx, dy, dz)
                for dx in (0, 1)
                for dy in (0, 1)
                for dz in (0, 1)
            ]
            for w, dx, dy, dz in weights:
                m = w > 0.0
                need[bx[m] + dx, by[m] + dy, bz[m] + dz] = True
            n_flat, cv = np.flatnonzero(need.ravel()), np.zeros(cs, dtype=np.float64)
            c_pts = lo + (s * spacing) * np.column_stack(np.unravel_index(n_flat, cs))
            for a in range(0, len(n_flat), INSIDE_CHUNK):
                cv.ravel()[n_flat[a : a + INSIDE_CHUNK]] = fn(c_pts[a : a + INSIDE_CHUNK])
            return sum(w * cv[bx + dx, by + dy, bz + dz] for w, dx, dy, dz in weights)

        kd_r = max(4.5 * spacing, 0.009)
        if len(mid_kd := np.flatnonzero((dist.ravel() > kd_r) & (dist.ravel() <= margin + 2.0 * spacing))):
            dist.ravel()[mid_kd] = _subgrid(2, mid_kd, lambda p: tree.query(p, eps=0.01)[0])
        if len(near_kd := np.flatnonzero(dist.ravel() <= kd_r)):
            dist.ravel()[near_kd] = tree.query(coords(near_kd))[0]
        inside = np.zeros(shape, dtype=bool)
        if mesh.is_watertight:
            bodies, shell = watertight_bodies(mesh), dist <= 1.8 * spacing
            labels, n_comp = ndimage.label(~shell)
            if n_comp:
                comp_ids, first_idx = np.unique(labels.ravel(), return_index=True)
                keep, comp_in = comp_ids > 0, np.zeros(n_comp + 1, dtype=bool)
                comp_in[comp_ids[keep]] = points_inside_mesh(coords(first_idx[keep]), mesh, bodies)
                inside = comp_in[labels]
            thin = np.flatnonzero((shell & (dist < margin)).ravel())
            for a in range(0, len(thin), INSIDE_CHUNK):
                inside.ravel()[thin[a : a + INSIDE_CHUNK]] = points_inside_mesh(
                    coords(thin[a : a + INSIDE_CHUNK]), mesh, bodies
                )
        else:
            from emr.geometry.certified import certified_enabled, fast_winding_soup

            if not certified_enabled():
                all_m = np.flatnonzero((dist < margin).ravel())
                for a in range(0, len(all_m), INSIDE_CHUNK):
                    inside.ravel()[all_m[a : a + INSIDE_CHUNK]] = points_inside_mesh(
                        coords(all_m[a : a + INSIDE_CHUNK]), mesh
                    )
            else:
                soup, r1, r2 = fast_winding_soup(mesh), 1.15 * spacing, 4.2 * spacing
                for s, lo_r, hi_r in ((4, r2, margin), (2, r1, r2)):
                    if len(sel := np.flatnonzero(((dist > lo_r) & (dist <= hi_r)).ravel())):
                        inside.ravel()[sel] = _subgrid(s, sel, lambda p: soup.winding(p, beta=1.8)) > 0.5
                fine = np.flatnonzero((dist.ravel() <= r1) & (dist.ravel() < margin))
                for a in range(0, len(fine), INSIDE_CHUNK):
                    inside.ravel()[fine[a : a + INSIDE_CHUNK]] = (
                        soup.winding(coords(fine[a : a + INSIDE_CHUNK]), beta=1.8) > 0.5
                    )
        return cls(origin=lo, spacing=spacing, values=np.where(inside, -dist, dist).astype(np.float32))

    def union(self, signed_distance: Any) -> ObjectSDFGrid:
        """This grid united with another solid, given by its signed distance ``f(points [N, 3]) -> [N]`` (m, object
        frame): the smaller of the two values at every node (evaluated in X slabs to bound peak memory).
        """
        nx, ny, nz = self.values.shape
        ax = self.origin[0] + self.spacing * np.arange(nx, dtype=np.float64)
        ay = self.origin[1] + self.spacing * np.arange(ny, dtype=np.float64)
        az = self.origin[2] + self.spacing * np.arange(nz, dtype=np.float64)
        yy, zz = np.meshgrid(ay, az, indexing="ij")
        yz = np.stack((yy.ravel(), zz.ravel()), axis=-1)
        out = np.empty_like(self.values)
        slab = max(1, min(16, max(1, 200_000 // max(1, ny * nz))))
        for x0 in range(0, nx, slab):
            x1 = min(x0 + slab, nx)
            xs = np.repeat(ax[x0:x1], ny * nz)
            pts = np.column_stack((xs, np.tile(yz, (x1 - x0, 1))))
            other = np.asarray(signed_distance(pts), np.float32).reshape(x1 - x0, ny, nz)
            out[x0:x1] = np.minimum(self.values[x0:x1], other)
        return type(self)(origin=self.origin, spacing=self.spacing, values=out)

    @classmethod
    def _hash_path(cls, mesh: Any, cache_dir: Path, kw: dict[str, Any]) -> Path:
        h = hashlib.sha1(np.ascontiguousarray(np.asarray(mesh.vertices, np.float64)).tobytes())
        h.update(np.ascontiguousarray(np.asarray(mesh.faces, np.int64)).tobytes() + repr(sorted(kw.items())).encode())
        return Path(cache_dir) / f"sdf_{h.hexdigest()[:20]}.npz"

    @classmethod
    def cached(cls, mesh: Any, cache_dir: Path | None, **kw: Any) -> ObjectSDFGrid:
        if (src := getattr(mesh, "_emr_mirror_of", None)) is not None:
            return cls.cached(src, cache_dir, **kw).reflect_x()
        if cache_dir is None:
            return cls.build(mesh, **kw)
        path = cls._hash_path(mesh, Path(cache_dir), kw)
        from emr.prep import Memo, build_lock, fast_prep

        global _GRID_MEMO
        if fast_prep() and _GRID_MEMO is None:
            _GRID_MEMO = Memo(limit=2)
        if path.is_file():
            return _GRID_MEMO.get(str(path.resolve()), lambda: cls._read(path)) if fast_prep() else cls._read(path)
        if fast_prep():
            with build_lock(path):
                grid = cls._read(path) if path.is_file() else cls._build_store(mesh, path, kw)
            return _GRID_MEMO.get(str(path.resolve()), lambda: grid)
        return cls._build_store(mesh, path, kw)

    @classmethod
    def _build_store(cls, mesh: Any, path: Path, kw: dict[str, Any]) -> ObjectSDFGrid:
        grid = cls.build(mesh, **kw)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, origin=grid.origin, spacing=grid.spacing, values=grid.values)
        os.replace(tmp, path)
        return grid

    @classmethod
    def _read(cls, path: Path) -> ObjectSDFGrid:
        with np.load(path) as z:
            return cls(origin=z["origin"], spacing=float(z["spacing"]), values=z["values"])

    def torch_sampler(self, dtype: Any):
        """``f(points [..., 3]) -> sdf [...]`` (torch, trilinear; far outside the grid: clamped)."""
        import torch

        vals, origin, n = (
            torch.as_tensor(self.values, dtype=dtype),
            torch.as_tensor(self.origin, dtype=dtype),
            torch.as_tensor(self.values.shape, dtype=dtype),
        )

        def f(p):
            g = torch.minimum(torch.clamp((p - origin) / self.spacing, min=0.0), n - 1.0001)
            i0 = torch.floor(g).long()
            w, x0, y0, z0 = g - i0.to(dtype), i0[..., 0], i0[..., 1], i0[..., 2]
            return sum(
                vals[x0 + dx, y0 + dy, z0 + dz]
                * (
                    (w[..., 0] if dx else 1 - w[..., 0])
                    * (w[..., 1] if dy else 1 - w[..., 1])
                    * (w[..., 2] if dz else 1 - w[..., 2])
                )
                for dx in (0, 1)
                for dy in (0, 1)
                for dz in (0, 1)
            )

        return f


def _torch_rodrigues(rot_vecs: Any) -> Any:
    """Differentiable Rodrigues ``[..., 3] -> [..., 3, 3]`` in PyTorch."""
    import torch

    orig_shape = rot_vecs.shape[:-1]
    rv = rot_vecs.reshape(-1, 3)
    angle = torch.norm(rv + 1e-12, dim=-1, keepdim=True)
    axis = rv / angle
    x, y, z = axis.unbind(-1)
    zeros = torch.zeros_like(x)
    K = torch.stack((zeros, -z, y, z, zeros, -x, -y, x, zeros), dim=-1).reshape(-1, 3, 3)
    ident = torch.eye(3, dtype=rv.dtype, device=rv.device).unsqueeze(0)
    sin_a, cos_a = torch.sin(angle).unsqueeze(-1), torch.cos(angle).unsqueeze(-1)
    return (ident + sin_a * K + (1.0 - cos_a) * (K @ K)).reshape(*orig_shape, 3, 3)


def _numpy_mano_torch_verts(model: Any, dtype: Any) -> Any:
    """Differentiable PyTorch LBS forward matching ``_NumpyManoModel`` for autograd penetration repair."""
    import torch

    v_tmpl = torch.as_tensor(np.asarray(model.v_template), dtype=dtype)
    posedirs = torch.as_tensor(np.asarray(model.posedirs), dtype=dtype)
    j_reg = torch.as_tensor(np.asarray(model.J_regressor), dtype=dtype)
    lbs_w = torch.as_tensor(np.asarray(model.lbs_weights), dtype=dtype)
    pose_mean = torch.as_tensor(np.asarray(model.pose_mean), dtype=dtype)
    parents = [int(p) for p in model.parents]
    j_rest = j_reg @ v_tmpl  # [16, 3]
    rel_j = [j_rest[0]] + [j_rest[i] - j_rest[parents[i]] for i in range(1, len(parents))]
    ident = torch.eye(3, dtype=dtype)

    def forward(go: Any, hp: Any, tr: Any) -> Any:
        B = go.shape[0]
        full_pose = torch.cat((go, hp), dim=1) + pose_mean.unsqueeze(0)
        rot_mats = _torch_rodrigues(full_pose.reshape(B, len(parents), 3))
        pose_feat = (rot_mats[:, 1:] - ident).reshape(B, -1)
        v_posed = v_tmpl.unsqueeze(0) + (pose_feat @ posedirs).reshape(B, -1, 3)
        rots: list[Any] = [rot_mats[:, 0]]
        poss: list[Any] = [rel_j[0].unsqueeze(0).expand(B, 3)]
        for i in range(1, len(parents)):
            p = parents[i]
            rots.append(rots[p] @ rot_mats[:, i])
            poss.append(torch.einsum("bij,j->bi", rots[p], rel_j[i]) + poss[p])
        R_all = torch.stack(rots, dim=1)  # [B, 16, 3, 3]
        t_all = torch.stack(poss, dim=1) - torch.einsum("bnij,nj->bni", R_all, j_rest)
        T_rot = torch.einsum("vn,bnij->bvij", lbs_w, R_all)
        T_tr = torch.einsum("vn,bni->bvi", lbs_w, t_all)
        return torch.einsum("bvij,bvj->bvi", T_rot, v_posed) + T_tr + tr.unsqueeze(1)

    return forward


def fix_penetration(
    mano_inputs: dict, object_poses: np.ndarray, sdf: ObjectSDFGrid, settings: PenetrationFixSettings | None = None
) -> tuple[dict, dict]:
    """Corrected MANO inputs (same keys as ``mano_inputs``) and a report."""
    import torch

    st, t0, model = settings or PenetrationFixSettings(), time.perf_counter(), mano_inputs["adapter"].model
    is_np_mano = bool(getattr(model, "_is_numpy_mano", False))
    dtype = torch.float32 if is_np_mano else getattr(model, "shapedirs", torch.zeros(1)).dtype
    go = torch.as_tensor(np.asarray(mano_inputs["global_orient"], np.float64), dtype=dtype)
    hp = torch.as_tensor(np.asarray(mano_inputs["hand_pose"], np.float64).reshape(len(go), -1), dtype=dtype)
    tr = torch.as_tensor(np.asarray(mano_inputs["transl"], np.float64), dtype=dtype)
    T, P = len(go), np.asarray(object_poses, np.float64)
    betas, Rt, to, f_sdf = (
        torch.zeros(T, int(getattr(model, "num_betas", 10)), dtype=dtype),
        torch.as_tensor(P[:, :3, :3], dtype=dtype),
        torch.as_tensor(P[:, :3, 3], dtype=dtype),
        sdf.torch_sampler(dtype),
    )
    np_mano_fwd = _numpy_mano_torch_verts(model, dtype) if is_np_mano else None

    def verts(dg, dh, dt):  # posed MANO vertices in the object frame; dt in mm
        if np_mano_fwd is not None:
            v = np_mano_fwd(go + dg, hp + dh, tr + dt / 1000.0)
        else:
            v = model(betas=betas, global_orient=go + dg, hand_pose=hp + dh, transl=tr + dt / 1000.0).vertices
        return torch.einsum("tij,tvi->tvj", Rt, v - to[:, None])

    with torch.no_grad():
        sd0 = f_sdf(verts(torch.zeros_like(go), torch.zeros_like(hp), torch.zeros_like(tr))) * 1000.0
    keep_mask = (sd0 <= st.keep_m * 1000.0).to(dtype)
    d_go, d_hp, d_tr = (torch.zeros_like(x, requires_grad=True) for x in (go, hp, tr))
    opt, tol, keep = torch.optim.Adam([d_go, d_hp, d_tr], lr=st.lr), st.tolerance_m * 1000.0, st.keep_m * 1000.0
    d2 = lambda x: x[2:] - 2 * x[1:-1] + x[:-2] if len(x) > 2 else x[:0]  # noqa: E731
    for _ in range(int(st.iters)):
        opt.zero_grad()
        sd = f_sdf(verts(d_go, d_hp, d_tr)) * 1000.0
        loss = (
            st.w_pen * (torch.relu(-sd - tol) ** 2).sum()
            + st.w_keep * ((torch.relu(sd - keep) * keep_mask) ** 2).sum()
            + st.w_rot * ((d_go**2).sum() + (d_hp**2).sum())
            + st.w_transl * (d_tr**2).sum()
            + st.w_smooth * ((d2(d_go) ** 2).sum() + (d2(d_hp) ** 2).sum() + (d2(d_tr) ** 2).sum())
        ) / T
        loss.backward()
        opt.step()
    with torch.no_grad():
        sd = f_sdf(verts(d_go, d_hp, d_tr)) * 1000.0
    dep0, dep1 = (-sd0).clamp(min=0).amax(1).numpy(), (-sd).clamp(min=0).amax(1).numpy()
    report = {
        "frames": T,
        "seconds": time.perf_counter() - t0,
        "max_depth_mm_median_before": float(np.median(dep0)),
        "max_depth_mm_median_after": float(np.median(dep1)),
        "max_depth_mm_p95_before": float(np.percentile(dep0, 95)),
        "max_depth_mm_p95_after": float(np.percentile(dep1, 95)),
        "rotation_offset_deg_median": float(np.degrees(np.median(d_go.detach().norm(dim=1).numpy()))),
        "finger_offset_deg_median": float(np.degrees(np.median(d_hp.detach().abs().amax(1).numpy()))),
        "translation_offset_mm_median": float(np.median(d_tr.detach().norm(dim=1).numpy())),
    }
    return {
        **mano_inputs,
        "global_orient": (go + d_go).detach().double().numpy(),
        "hand_pose": (hp + d_hp).detach().double().numpy(),
        "transl": (tr + d_tr / 1000.0).detach().double().numpy(),
    }, report


def fixed_episode(
    episode: Any, settings: PenetrationFixSettings | None = None, cache_dir: Path | None = None
) -> tuple[Any, dict]:
    """Copy of a GRAB episode whose hand is corrected by :func:`fix_penetration`."""
    st, mi = settings or PenetrationFixSettings(), getattr(episode, "mano_inputs", None)
    if mi is None:
        raise ValueError("the episode keeps no MANO inputs (load it with datasets.grab.load_grab_sequence)")
    fixed, report = fix_penetration(
        mi,
        episode.object_poses,
        ObjectSDFGrid.cached(
            episode.object_mesh,
            cache_dir,
            spacing=st.grid_m,
            margin=st.grid_margin_m,
            surface_samples=st.surface_samples,
        ),
        st,
    )
    hand = mi["adapter"].sequence(
        fixed["global_orient"],
        fixed["hand_pose"],
        transl=fixed["transl"],
        fps=episode.hand.fps,
        meta={**episode.hand.meta, "penetration_fix": st.to_dict()},
    )
    return replace(
        episode, hand=hand, meta={**episode.meta, "penetration_fix": {**st.to_dict(), **report}}, mano_inputs=fixed
    ), report


__all__ = ["ObjectSDFGrid", "PenetrationFixSettings", "fix_penetration", "fixed_episode"]
