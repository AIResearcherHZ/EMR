"""Dependency-free offscreen triangle rasterizer (torch) for qualitative videos."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import trimesh

from extreme_motion_retargeting._platform import default_torch_device

_MAX_PAIRS, _EMPTY_KEY, _FACE_MASK = 1 << 23, torch.iinfo(torch.int64).max, 0xFFFFFFFF
ColorLike = Sequence[float] | np.ndarray


@dataclass(frozen=True)
class Camera:
    """Perspective pinhole camera."""

    rotation: np.ndarray
    position: np.ndarray
    fov_y: float = 40.0
    near: float = 1e-3

    @property
    def forward(self) -> np.ndarray:
        """``[3]`` unit viewing direction in world coordinates."""
        return self.rotation[2]

    def focal(self, height: int) -> float:
        """Focal length in pixels for an image ``height`` pixels tall."""
        return 0.5 * height / math.tan(math.radians(self.fov_y) / 2.0)

    def project(self, points: np.ndarray, width: int, height: int) -> np.ndarray:
        """Project world ``points [N, 3]`` to image coordinates ``[N, 2]`` (x right, y down)."""
        cam, f = (np.asarray(points, dtype=np.float64) - self.position) @ self.rotation.T, self.focal(height)
        return np.stack([f * cam[:, 0] / cam[:, 2] + 0.5 * width, f * cam[:, 1] / cam[:, 2] + 0.5 * height], -1)


def look_at(
    eye: ColorLike, target: ColorLike, up: ColorLike = (0.0, 0.0, 1.0), fov_y: float = 40.0, near: float = 1e-3
) -> Camera:
    """Camera at ``eye`` looking at ``target`` with ``up`` pointing up in the image."""
    eye = np.asarray(eye, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - eye
    if (norm := np.linalg.norm(forward)) < 1e-12:
        raise ValueError("eye and target coincide")
    forward, up = forward / norm, np.asarray(up, dtype=np.float64)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-8 * max(np.linalg.norm(up), 1e-12):
        right = np.cross(forward, np.eye(3)[int(np.argmin(np.abs(forward)))])
    right /= np.linalg.norm(right)
    return Camera(np.stack([right, np.cross(forward, right), forward]), eye, float(fov_y), float(near))


def bounding_sphere(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Approximate bounding sphere ``(centre [3], radius)``: bounding-box centre, max distance."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(points):
        raise ValueError("no points to bound")
    center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    return center, max(float(np.linalg.norm(points - center, axis=1).max()), 1e-6)


def frame_points(
    points: np.ndarray,
    view_dir: ColorLike = (0.0, 1.0, -0.5),
    up: ColorLike = (0.0, 0.0, 1.0),
    fov_y: float = 40.0,
    aspect: float = 4.0 / 3.0,
    margin: float = 1.1,
) -> Camera:
    """Camera looking along ``view_dir`` that fits the bounding sphere of ``points`` in view."""
    center, radius = bounding_sphere(points)
    vd, half_y = np.asarray(view_dir, dtype=np.float64), math.radians(fov_y) / 2.0
    distance = margin * radius / math.sin(min(math.atan(math.tan(half_y) * aspect), half_y))
    return look_at(
        center - distance * (vd / np.linalg.norm(vd)), center, up, fov_y, max(1e-4, 0.01 * (distance - margin * radius))
    )


def _as_rgba(color: ColorLike, n: int | None = None) -> np.ndarray:
    raw = np.asarray(color)
    c = raw.astype(np.float64)
    if c.shape[-1] not in (3, 4):
        raise ValueError(f"colours need 3 or 4 channels, got shape {c.shape}")
    c = c / 255.0 if (raw.dtype == np.uint8 or (c.size and c.max() > 1.0)) else c
    c = np.concatenate([c, np.ones(c.shape[:-1] + (1,))], axis=-1) if c.shape[-1] == 3 else c
    return np.clip(np.broadcast_to(c, (n, 4)) if n is not None else c, 0.0, 1.0)


def _cylinder_batch(
    starts: np.ndarray, ends: np.ndarray, radius: float, sections: int
) -> tuple[np.ndarray, np.ndarray]:
    axis = ends - starts
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    keep = length[:, 0] > 1e-12
    starts, ends, axis, length = starts[keep], ends[keep], axis[keep], length[keep]
    if not (n := len(starts)):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    z = axis / length
    x = np.cross(z, np.where(np.abs(z[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]])))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    ang = 2.0 * np.pi * np.arange(sections) / sections
    ring = radius * (np.cos(ang)[None, :, None] * x[:, None] + np.sin(ang)[None, :, None] * np.cross(z, x)[:, None])
    verts = np.concatenate([starts[:, None] + ring, ends[:, None] + ring, starts[:, None], ends[:, None]], axis=1)
    s, s1, bc, tc = np.arange(sections), (np.arange(sections) + 1) % sections, 2 * sections, 2 * sections + 1
    faces = np.concatenate(
        [
            np.stack([s, s1, sections + s1], 1),
            np.stack([s, sections + s1, sections + s], 1),
            np.stack([np.full(sections, bc), s1, s], 1),
            np.stack([np.full(sections, tc), sections + s, sections + s1], 1),
        ]
    )
    return verts.reshape(-1, 3), (faces[None] + (2 * sections + 2) * np.arange(n)[:, None, None]).reshape(-1, 3)


@dataclass
class _Mesh:
    vertices: torch.Tensor
    faces: torch.Tensor
    colors: torch.Tensor
    smooth: bool


class Scene:
    """Collection of coloured triangle meshes rendered by :meth:`render`."""

    def __init__(
        self,
        background: ColorLike = (1.0, 1.0, 1.0),
        ambient: float = 0.35,
        diffuse: float = 0.65,
        light_dir: ColorLike | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.background, self.ambient, self.diffuse = _as_rgba(background)[:3], float(ambient), float(diffuse)
        self.light_dir = None if light_dir is None else np.asarray(light_dir, dtype=np.float64)
        self.device = torch.device(default_torch_device() if device is None else device)
        self._meshes: list[_Mesh] = []
        self._static: tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool] | None = None
        self._cache: tuple[torch.Tensor, ...] | None = None

    def clear(self) -> None:
        """Remove all geometry (lighting and background are kept)."""
        self._meshes.clear()
        self._static = self._cache = None

    def truncate(self, count: int) -> None:
        """Drop the meshes added after the first ``count``."""
        if count < len(self._meshes):
            del self._meshes[count:]
            self._static = self._cache = None

    @property
    def num_meshes(self) -> int:
        """Number of meshes added so far (each ``add_*`` call adds one, ``head=True`` two)."""
        return len(self._meshes)

    @property
    def num_faces(self) -> int:
        """Total number of triangles currently in the scene."""
        return sum(len(m.faces) for m in self._meshes)

    def vertices(self) -> np.ndarray:
        """``[V, 3]`` float64 array of all vertices (e.g. to frame them with :func:`frame_points`)."""
        return (
            torch.cat([m.vertices for m in self._meshes]).double().cpu().numpy() if self._meshes else np.zeros((0, 3))
        )

    def update_vertices(
        self, index: int, vertices: np.ndarray | torch.Tensor, vertex_colors: ColorLike | None = None
    ) -> None:
        """Replace the vertices of mesh ``index`` (insertion order) keeping faces and colours."""
        mesh = self._meshes[index]
        new = (
            vertices.to(self.device, torch.float32).reshape(-1, 3)
            if isinstance(vertices, torch.Tensor)
            else torch.from_numpy(np.ascontiguousarray(vertices, dtype=np.float32)).to(self.device).reshape(-1, 3)
        )
        if new.shape != mesh.vertices.shape:
            raise ValueError(f"expected vertices of shape {tuple(mesh.vertices.shape)}, got {tuple(new.shape)}")
        mesh.vertices = new
        if vertex_colors is not None:
            mesh.colors = torch.from_numpy(np.ascontiguousarray(_as_rgba(vertex_colors), dtype=np.float32)).to(
                self.device
            )
            self._static = None
        self._cache = None

    def add_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        color: ColorLike = (0.7, 0.7, 0.7),
        vertex_colors: np.ndarray | None = None,
        smooth: bool = True,
    ) -> Scene:
        """Add a triangle mesh."""
        vertices, faces = (
            np.asarray(vertices, dtype=np.float64).reshape(-1, 3),
            np.asarray(faces, dtype=np.int64).reshape(-1, 3),
        )
        if len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError("face indices out of range")
        n = len(vertices)
        if vertex_colors is not None:
            vc = np.asarray(vertex_colors)
            if len(vc) != n:
                raise ValueError(f"vertex_colors has {len(vc)} rows for {n} vertices")
            colors = _as_rgba(vc)
        else:
            colors = _as_rgba(color, n).copy()
        dev = self.device
        self._meshes.append(
            _Mesh(
                torch.from_numpy(np.ascontiguousarray(vertices, dtype=np.float32)).to(dev),
                torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64)).to(dev),
                torch.from_numpy(np.ascontiguousarray(colors, dtype=np.float32)).to(dev),
                bool(smooth),
            )
        )
        self._static = self._cache = None
        return self

    def add_trimesh(self, mesh: trimesh.Trimesh, color: ColorLike = (0.7, 0.7, 0.7), smooth: bool = True) -> Scene:
        """Add a :class:`trimesh.Trimesh` with a single colour."""
        return self.add_mesh(mesh.vertices, mesh.faces, color=color, smooth=smooth)

    def add_spheres(
        self, centers: np.ndarray, radius: float | np.ndarray, color: ColorLike = (0.9, 0.1, 0.1), subdivisions: int = 2
    ) -> Scene:
        """Add spheres (point markers, e.g. contact targets)."""
        centers = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
        if not (n := len(centers)):
            return self
        sph = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
        unit_v, unit_f, cols = np.asarray(sph.vertices), np.asarray(sph.faces), _as_rgba(color)
        verts = (
            centers[:, None] + np.broadcast_to(np.asarray(radius, dtype=np.float64), (n,))[:, None, None] * unit_v[None]
        )
        return self.add_mesh(
            verts.reshape(-1, 3),
            (unit_f[None] + len(unit_v) * np.arange(n)[:, None, None]).reshape(-1, 3),
            vertex_colors=np.repeat(cols, len(unit_v), axis=0)
            if cols.ndim == 2
            else np.broadcast_to(cols, (n * len(unit_v), 4)),
            smooth=True,
        )

    def add_segments(
        self,
        starts: np.ndarray,
        ends: np.ndarray,
        radius: float,
        color: ColorLike = (0.1, 0.3, 0.9),
        sections: int = 8,
        head: bool = False,
    ) -> Scene:
        """Add line segments as thin capped cylinders, optionally with a cone arrow head."""
        starts, ends = (
            np.asarray(starts, dtype=np.float64).reshape(-1, 3),
            np.asarray(ends, dtype=np.float64).reshape(-1, 3),
        )
        if starts.shape != ends.shape:
            raise ValueError("starts and ends must have the same shape")
        if not len(starts):
            return self
        shaft_ends = (
            ends
            - (axis := ends - starts)
            / np.maximum(length := np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
            * np.minimum(6.0 * radius, 0.5 * length)
            if head
            else ends
        )
        verts, faces = _cylinder_batch(starts, shaft_ends, radius, sections)
        if len(faces):
            self.add_mesh(verts, faces, color=color, smooth=False)
        if head:
            cv, cf = _cylinder_batch(shaft_ends, ends, 2.5 * radius, sections)
            if len(cf):
                cv = cv.reshape(-1, 2 * sections + 2, 3)
                cv[:, sections : 2 * sections] = cv[:, 2 * sections + 1 : 2 * sections + 2]
                self.add_mesh(cv.reshape(-1, 3), cf, color=color, smooth=False)
        return self

    def _gather(self) -> tuple[torch.Tensor, ...]:
        if self._cache is not None:
            return self._cache
        if self._static is None:
            offset, faces, smooth, any_smooth = 0, [], [], False
            for m in self._meshes:
                faces.append(m.faces + offset)
                smooth.append(torch.full((len(m.faces),), m.smooth, dtype=torch.bool, device=self.device))
                any_smooth, offset = any_smooth or m.smooth, offset + len(m.vertices)
            self._static = (
                torch.cat(faces),
                torch.cat([m.colors for m in self._meshes]),
                torch.cat(smooth),
                any_smooth,
            )
        f, cols, smooth_t, any_smooth = self._static
        verts = torch.cat([m.vertices for m in self._meshes])
        tri = verts[f]
        face_n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
        vert_n = (
            (vn := torch.zeros_like(verts).index_add_(0, f.reshape(-1), face_n.repeat_interleave(3, dim=0)))
            / vn.norm(dim=-1, keepdim=True).clamp_min(1e-20)
            if any_smooth
            else verts[:0]
        )
        self._cache = (verts, f, cols, vert_n, face_n / face_n.norm(dim=-1, keepdim=True).clamp_min(1e-20), smooth_t)
        return self._cache

    def render(self, camera: Camera, width: int = 640, height: int = 480, ssaa: int = 2) -> np.ndarray:
        """Render the scene."""
        ssaa = max(1, int(ssaa))
        rgb = self.render_tensor(camera, width * ssaa, height * ssaa)
        rgb = torch.nn.functional.avg_pool2d(rgb.permute(2, 0, 1)[None], ssaa)[0].permute(1, 2, 0) if ssaa > 1 else rgb
        return (rgb.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()

    def render_tensor(self, camera: Camera, width: int, height: int) -> torch.Tensor:
        """Render at exactly ``width x height`` (no anti-aliasing); float ``[H, W, 3]`` on device."""
        dev = self.device
        out = torch.as_tensor(self.background, dtype=torch.float32, device=dev).expand(height, width, 3).clone()
        if self.num_faces == 0:
            return out
        verts, faces, cols, vert_n, face_n, smooth = self._gather()
        cam = (verts - torch.as_tensor(camera.position, dtype=torch.float32, device=dev)) @ torch.as_tensor(
            camera.rotation, dtype=torch.float32, device=dev
        ).T
        f, z = camera.focal(height), cam[:, 2]
        screen = torch.stack([f * cam[:, 0] / z + 0.5 * width, f * cam[:, 1] / z + 0.5 * height], dim=-1)
        coeffs, ok = _edge_coefficients(screen, faces)
        valid = ok & (z[faces] > camera.near).all(dim=1)
        opaque = valid & (cols[:, 3][faces].min(dim=1).values >= 1.0 - 1e-6)
        transparent, shading = valid & ~opaque, (verts, faces, cols, vert_n, face_n, smooth, z)
        key_o = _rasterize(screen, z, faces, coeffs, opaque, width, height)
        if (hit_o := key_o != _EMPTY_KEY).any():
            pix = hit_o.nonzero()[:, 0]
            out.view(-1, 3)[pix] = self._shade(pix, key_o[pix], coeffs, width, camera, shading)[:, :3]
        if transparent.any():
            key_t = _rasterize(screen, z, faces, coeffs, transparent, width, height)
            if (hit_t := (key_t != _EMPTY_KEY) & ((key_t >> 32) < (key_o >> 32))).any():
                pix = hit_t.nonzero()[:, 0]
                rgba, flat = self._shade(pix, key_t[pix], coeffs, width, camera, shading), out.view(-1, 3)
                flat[pix] = rgba[:, 3:4] * rgba[:, :3] + (1.0 - rgba[:, 3:4]) * flat[pix]
        return out

    def _shade(
        self,
        pix: torch.Tensor,
        key: torch.Tensor,
        coeffs: torch.Tensor,
        width: int,
        camera: Camera,
        shading: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        verts, faces, cols, vert_n, face_n, smooth, z = shading
        face = (key & _FACE_MASK).to(torch.int64)
        px, py, fv = (
            (pix % width).to(torch.float32) + 0.5,
            torch.div(pix, width, rounding_mode="floor").to(torch.float32) + 0.5,
            faces[face],
        )
        w = _barycentrics(coeffs[face], px, py) / z[fv]
        w = w / w.sum(dim=1, keepdim=True)
        color, fn = (w[..., None] * cols[fv]).sum(dim=1), face_n[face]
        n = (
            (nv := torch.where(smooth[face, None], (w[..., None] * vert_n[fv]).sum(dim=1), fn))
            / nv.norm(dim=-1, keepdim=True).clamp_min(1e-20)
            if (len(vert_n) and smooth[face].any())
            else fn
        )
        to_eye = torch.as_tensor(camera.position, dtype=torch.float32, device=pix.device) - (
            w[..., None] * verts[fv]
        ).sum(dim=1)
        n = n * (1.0 - 2.0 * ((fn * to_eye).sum(-1, keepdim=True) < 0).to(n.dtype))
        light = (
            to_eye / to_eye.norm(dim=-1, keepdim=True).clamp_min(1e-20)
            if self.light_dir is None
            else (
                (ld := torch.as_tensor(self.light_dir, dtype=torch.float32, device=pix.device)) / ld.norm()
            ).expand_as(n)
        )
        return torch.cat(
            [
                color[:, :3] * (self.ambient + self.diffuse * (n * light).sum(-1, keepdim=True).clamp_min(0.0)),
                color[:, 3:4],
            ],
            dim=1,
        )


def _edge_coefficients(screen: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p = screen[faces]
    x, y = p[..., 0], p[..., 1]
    x1, y1, x2, y2 = x.roll(-1, dims=1), y.roll(-1, dims=1), x.roll(-2, dims=1), y.roll(-2, dims=1)
    a, b, c = y1 - y2, x2 - x1, x1 * y2 - x2 * y1
    area = c.sum(dim=1, keepdim=True)
    good = area[:, 0].abs() > 1e-9
    return torch.stack([a, b, c], dim=-1) / torch.where(good[:, None], area, torch.ones_like(area))[
        ..., None
    ], good & torch.isfinite(area[:, 0])


def _barycentrics(coeffs: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    return coeffs[..., 0] * px[:, None] + coeffs[..., 1] * py[:, None] + coeffs[..., 2]


def _rasterize(
    screen: torch.Tensor,
    z: torch.Tensor,
    faces: torch.Tensor,
    coeffs: torch.Tensor,
    mask: torch.Tensor,
    width: int,
    height: int,
) -> torch.Tensor:
    dev = screen.device
    zbuf = torch.full((height * width,), _EMPTY_KEY, dtype=torch.int64, device=dev)
    if not len(ids := mask.nonzero()[:, 0]):
        return zbuf
    p = screen[faces[ids]]
    lo, hi = p.amin(dim=1), p.amax(dim=1)
    x0, y0 = torch.ceil(lo[:, 0] - 0.5).clamp_min(0), torch.ceil(lo[:, 1] - 0.5).clamp_min(0)
    bw, bh = (
        (torch.floor(hi[:, 0] - 0.5).clamp_max(width - 1) - x0 + 1).clamp_min(0).to(torch.int64),
        (torch.floor(hi[:, 1] - 0.5).clamp_max(height - 1) - y0 + 1).clamp_min(0).to(torch.int64),
    )
    on_screen = (bw > 0) & (bh > 0)
    ids, bw, bh, x0, y0 = (
        ids[on_screen],
        bw[on_screen],
        bh[on_screen],
        x0[on_screen].to(torch.int64),
        y0[on_screen].to(torch.int64),
    )
    if not len(ids):
        return zbuf
    counts, inv_z, tri_coeffs, ends_dev = bw * bh, 1.0 / z[faces[ids]], coeffs[ids], torch.cumsum(bw * bh, 0)
    total_all = int(ends_dev[-1])
    if total_all <= _MAX_PAIRS:
        bounds, ends = [0, len(ids)], None
    else:
        ends, bounds = ends_dev.cpu(), [0]
        while bounds[-1] < len(ids):
            start = bounds[-1]
            bounds.append(
                max(
                    int(torch.searchsorted(ends, (0 if start == 0 else int(ends[start - 1])) + _MAX_PAIRS, right=True)),
                    start + 1,
                )
            )
    for s, e in zip(bounds[:-1], bounds[1:], strict=True):
        c = counts[s:e]
        total = total_all if ends is None else int(ends[e - 1]) - (0 if s == 0 else int(ends[s - 1]))
        local_face = torch.repeat_interleave(torch.arange(e - s, device=dev), c, output_size=total)
        local = (
            torch.arange(total, device=dev)
            - ((ends_dev - counts) if ends is None else (torch.cumsum(c, 0) - c))[local_face]
        )
        wpair = bw[s:e][local_face]
        px, py = (
            x0[s:e][local_face] + local % wpair,
            y0[s:e][local_face] + torch.div(local, wpair, rounding_mode="floor"),
        )
        bary = _barycentrics(tri_coeffs[s:e][local_face], px.to(torch.float32) + 0.5, py.to(torch.float32) + 0.5)
        inside = (bary >= -1e-6).all(dim=1)
        bary, local_face, px, py = bary[inside], local_face[inside], px[inside], py[inside]
        depth = 1.0 / (bary * inv_z[s:e][local_face]).sum(dim=1)
        ok = depth > 0
        zbuf.scatter_reduce_(
            0,
            py[ok] * width + px[ok],
            (depth[ok].view(torch.int32).to(torch.int64) << 32) | ids[s:e][local_face[ok]],
            reduce="amin",
        )
    return zbuf


def _default_font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def compose_panels(
    images: Sequence[np.ndarray],
    titles: Sequence[str] | None = None,
    ncols: int | None = None,
    title_height: int = 24,
    gap: int = 4,
    background: tuple[int, int, int] = (255, 255, 255),
    text_color: tuple[int, int, int] = (0, 0, 0),
    font_size: int = 16,
) -> np.ndarray:
    """Tile uint8 RGB images side by side (or on a grid) with a title strip above each."""
    from PIL import Image, ImageDraw

    if not len(images):
        raise ValueError("no panels to compose")
    if titles is not None and len(titles) != len(images):
        raise ValueError("titles and images differ in length")
    strip, ncols = (
        (title_height if (titles is not None and any(t for t in titles) and title_height > 0) else 0),
        (len(images) if ncols is None else max(1, int(ncols))),
    )
    nrows, cell_h, cell_w = (
        math.ceil(len(images) / ncols),
        max(im.shape[0] for im in images),
        max(im.shape[1] for im in images),
    )
    canvas = Image.new("RGB", (gap + ncols * (cell_w + gap), gap + nrows * (strip + cell_h + gap)), tuple(background))
    draw, font = ImageDraw.Draw(canvas), _default_font(font_size)
    for k, im in enumerate(images):
        im = np.repeat(a[..., None], 3, axis=-1) if (a := np.asarray(im)).ndim == 2 else a
        r, c = divmod(k, ncols)
        x, y = gap + c * (cell_w + gap), gap + r * (strip + cell_h + gap)
        if strip and titles[k]:
            text = str(titles[k])
            box = draw.textbbox((0, 0), text, font=font)
            draw.text(
                (
                    x + max(0, (im.shape[1] - (box[2] - box[0])) // 2),
                    y + max(0, (strip - (box[3] - box[1])) // 2) - box[1],
                ),
                text,
                fill=tuple(text_color),
                font=font,
            )
        canvas.paste(Image.fromarray(np.ascontiguousarray(im[..., :3]).astype(np.uint8)), (x, y + strip))
    return np.asarray(canvas)


def draw_text(
    image: np.ndarray,
    text: str,
    xy: tuple[int, int] = (6, 6),
    color: tuple[int, int, int] = (0, 0, 0),
    font_size: int = 14,
) -> np.ndarray:
    """Return a copy of uint8 RGB ``image`` with ``text`` drawn at pixel ``xy`` (top-left)."""
    from PIL import Image, ImageDraw

    canvas = Image.fromarray(np.ascontiguousarray(image[..., :3]).astype(np.uint8))
    ImageDraw.Draw(canvas).text(xy, text, fill=tuple(color), font=_default_font(font_size))
    return np.asarray(canvas)
