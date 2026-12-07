"""Dependency-free offscreen triangle rasterizer (torch) for qualitative videos.

No OpenGL/EGL is required: triangles are rasterized with a z-buffer written in torch, so the
same code runs on CPU (tests) and GPU (video rendering). Every triangle enumerates the pixel
centres of its screen-space bounding box (the pairs are generated with ``repeat_interleave``,
chunked to bound memory); a pixel keeps the nearest covering triangle through one
``scatter_reduce(amin)`` over packed ``(depth bits << 32) | face id`` int64 keys, which is an
exact, deterministic z-test (ties go to the lower face id). Shading is done afterwards, once
per pixel: perspective-correct barycentrics interpolate per-vertex colours and (optionally)
smooth normals; lighting is Lambert + ambient with two-sided normals.

Conventions
-----------
* Camera frame is OpenCV-like: ``x`` right, ``y`` down, ``z`` forward (into the scene).
* Pixel ``(row i, col j)`` has its centre at image coordinates ``(j + 0.5, i + 0.5)``.
* Triangles with a vertex closer than the near plane are dropped (no clipping); the
  auto-framing helper :func:`frame_points` keeps the whole scene in front of the camera.
* Transparency (alpha < 1) is a single layer: the nearest transparent surface in front of
  the opaque one is blended over it; transparent surfaces do not blend with each other.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import trimesh

from extreme_motion_retargeting._platform import default_torch_device

# Upper bound on the number of (triangle, pixel) pairs processed at once.
_MAX_PAIRS = 1 << 23
_EMPTY_KEY = torch.iinfo(torch.int64).max
_FACE_MASK = 0xFFFFFFFF

ColorLike = Sequence[float] | np.ndarray


@dataclass(frozen=True)
class Camera:
    """Perspective pinhole camera.

    Attributes:
        rotation: ``[3, 3]`` world-to-camera rotation; its rows are the camera ``x`` (right),
            ``y`` (down) and ``z`` (forward) axes expressed in world coordinates.
        position: ``[3]`` camera centre in world coordinates.
        fov_y: vertical field of view in degrees.
        near: near-plane distance; triangles with a vertex closer than this are dropped.
    """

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
        cam = (np.asarray(points, dtype=np.float64) - self.position) @ self.rotation.T
        f = self.focal(height)
        return np.stack(
            [f * cam[:, 0] / cam[:, 2] + 0.5 * width, f * cam[:, 1] / cam[:, 2] + 0.5 * height], -1
        )


def look_at(
    eye: ColorLike,
    target: ColorLike,
    up: ColorLike = (0.0, 0.0, 1.0),
    fov_y: float = 40.0,
    near: float = 1e-3,
) -> Camera:
    """Camera at ``eye`` looking at ``target`` with ``up`` pointing up in the image.

    Args:
        eye: ``[3]`` camera position.
        target: ``[3]`` point at the image centre.
        up: ``[3]`` world direction that appears upward; must not be parallel to the view
            direction (a perpendicular fallback is chosen if it is).
        fov_y: vertical field of view in degrees.
        near: near-plane distance.
    """
    eye = np.asarray(eye, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - eye
    norm = np.linalg.norm(forward)
    if norm < 1e-12:
        raise ValueError("eye and target coincide")
    forward /= norm
    up = np.asarray(up, dtype=np.float64)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-8 * max(np.linalg.norm(up), 1e-12):
        alt = np.eye(3)[int(np.argmin(np.abs(forward)))]
        right = np.cross(forward, alt)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return Camera(np.stack([right, down, forward]), eye, float(fov_y), float(near))


def bounding_sphere(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Approximate bounding sphere ``(centre [3], radius)``: bounding-box centre, max distance."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        raise ValueError("no points to bound")
    center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    radius = float(np.linalg.norm(points - center, axis=1).max())
    return center, max(radius, 1e-6)


def frame_points(
    points: np.ndarray,
    view_dir: ColorLike = (0.0, 1.0, -0.5),
    up: ColorLike = (0.0, 0.0, 1.0),
    fov_y: float = 40.0,
    aspect: float = 4.0 / 3.0,
    margin: float = 1.1,
) -> Camera:
    """Camera looking along ``view_dir`` that fits the bounding sphere of ``points`` in view.

    Args:
        points: ``[N, 3]`` points to frame (e.g. all mesh vertices of every panel, so that
            panels rendered with the same camera stay comparable).
        view_dir: ``[3]`` viewing direction (from the camera towards the scene).
        up: ``[3]`` world up direction of the image.
        fov_y: vertical field of view in degrees.
        aspect: image ``width / height``; the smaller of the two fields of view is used.
        margin: extra scale (> 1 leaves a border around the sphere).
    """
    center, radius = bounding_sphere(points)
    view_dir = np.asarray(view_dir, dtype=np.float64)
    view_dir = view_dir / np.linalg.norm(view_dir)
    half_y = math.radians(fov_y) / 2.0
    half_x = math.atan(math.tan(half_y) * aspect)
    distance = margin * radius / math.sin(min(half_x, half_y))
    near = max(1e-4, 0.01 * (distance - margin * radius))
    return look_at(center - distance * view_dir, center, up, fov_y, near)


def _as_rgba(color: ColorLike, n: int | None = None) -> np.ndarray:
    """Normalize colours to float ``[..., 4]`` in ``[0, 1]``.

    ``uint8`` arrays, and any input with a value above 1, are read as 0-255 and rescaled.
    """
    raw = np.asarray(color)
    c = raw.astype(np.float64)
    if c.shape[-1] not in (3, 4):
        raise ValueError(f"colours need 3 or 4 channels, got shape {c.shape}")
    if raw.dtype == np.uint8 or (c.size and c.max() > 1.0):
        c = c / 255.0
    if c.shape[-1] == 3:
        c = np.concatenate([c, np.ones(c.shape[:-1] + (1,))], axis=-1)
    if n is not None:
        c = np.broadcast_to(c, (n, 4))
    return np.clip(c, 0.0, 1.0)


def _unit_sphere(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    return np.asarray(sphere.vertices), np.asarray(sphere.faces)


def _cylinder_batch(
    starts: np.ndarray, ends: np.ndarray, radius: float, sections: int
) -> tuple[np.ndarray, np.ndarray]:
    """Capped cylinders around segments ``starts [N, 3] -> ends [N, 3]`` as one mesh."""
    axis = ends - starts
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    keep = length[:, 0] > 1e-12
    starts, ends, axis, length = starts[keep], ends[keep], axis[keep], length[keep]
    n = len(starts)
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    z = axis / length
    helper = np.where(np.abs(z[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    x = np.cross(z, helper)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    ang = 2.0 * np.pi * np.arange(sections) / sections
    ring = radius * (np.cos(ang)[None, :, None] * x[:, None] + np.sin(ang)[None, :, None] * y[:, None])
    # Per cylinder: [bottom ring (S), top ring (S), bottom centre, top centre].
    verts = np.concatenate(
        [starts[:, None] + ring, ends[:, None] + ring, starts[:, None], ends[:, None]], axis=1
    )
    s = np.arange(sections)
    s1 = (s + 1) % sections
    bc, tc = 2 * sections, 2 * sections + 1
    faces = np.concatenate(
        [
            np.stack([s, s1, sections + s1], 1),
            np.stack([s, sections + s1, sections + s], 1),
            np.stack([np.full(sections, bc), s1, s], 1),
            np.stack([np.full(sections, tc), sections + s, sections + s1], 1),
        ]
    )
    stride = 2 * sections + 2
    faces = (faces[None] + stride * np.arange(n)[:, None, None]).reshape(-1, 3)
    return verts.reshape(-1, 3), faces


@dataclass
class _Mesh:
    """One mesh, stored on the scene's device."""

    vertices: torch.Tensor  # [V, 3] float32
    faces: torch.Tensor  # [F, 3] int64
    colors: torch.Tensor  # [V, 4] float32 in [0, 1]
    smooth: bool


class Scene:
    """Collection of coloured triangle meshes rendered by :meth:`render`.

    Args:
        background: RGB background colour (floats in ``[0, 1]`` or uint8 range).
        ambient: ambient light coefficient.
        diffuse: Lambert coefficient (``ambient + diffuse`` = brightness of a lit face).
        light_dir: ``None`` for a headlight (a light at the camera position, so every visible
            surface is lit from the viewer), or a fixed world-space direction *towards* a
            directional light.
        device: torch device used for rasterization (``None``: CUDA if available).
    """

    def __init__(
        self,
        background: ColorLike = (1.0, 1.0, 1.0),
        ambient: float = 0.35,
        diffuse: float = 0.65,
        light_dir: ColorLike | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.background = _as_rgba(background)[:3]
        self.ambient = float(ambient)
        self.diffuse = float(diffuse)
        self.light_dir = None if light_dir is None else np.asarray(light_dir, dtype=np.float64)
        self.device = torch.device(default_torch_device() if device is None else device)
        self._meshes: list[_Mesh] = []
        self._cache: tuple[torch.Tensor, ...] | None = None

    def clear(self) -> None:
        """Remove all geometry (lighting and background are kept)."""
        self._meshes.clear()
        self._cache = None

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
        if not self._meshes:
            return np.zeros((0, 3))
        return torch.cat([m.vertices for m in self._meshes]).double().cpu().numpy()

    def update_vertices(self, index: int, vertices: np.ndarray | torch.Tensor) -> None:
        """Replace the vertices of mesh ``index`` (insertion order) keeping faces and colours.

        Cheaper than rebuilding the scene when only poses change between video frames.
        """
        mesh = self._meshes[index]
        new = torch.as_tensor(vertices).to(self.device, torch.float32).reshape(-1, 3)
        if new.shape != mesh.vertices.shape:
            raise ValueError(f"expected vertices of shape {tuple(mesh.vertices.shape)}, got {tuple(new.shape)}")
        mesh.vertices = new
        self._cache = None

    def add_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        color: ColorLike = (0.7, 0.7, 0.7),
        vertex_colors: np.ndarray | None = None,
        smooth: bool = True,
    ) -> Scene:
        """Add a triangle mesh.

        Args:
            vertices: ``[V, 3]`` world-space vertices.
            faces: ``[F, 3]`` vertex indices.
            color: RGB(A) colour of the whole mesh (ignored if ``vertex_colors`` is given).
            vertex_colors: optional ``[V, 3|4]`` per-vertex colours, interpolated over faces
                (e.g. contact vertices tinted).
            smooth: interpolate area-weighted vertex normals (``False``: flat face normals,
                better for CAD meshes with sharp edges).

        Returns:
            ``self`` (for chaining).
        """
        vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        if len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError("face indices out of range")
        n = len(vertices)
        if vertex_colors is not None:
            vertex_colors = np.asarray(vertex_colors)
            if len(vertex_colors) != n:
                raise ValueError(f"vertex_colors has {len(vertex_colors)} rows for {n} vertices")
            colors = _as_rgba(vertex_colors)
        else:
            colors = _as_rgba(color, n).copy()
        dev = self.device
        self._meshes.append(
            _Mesh(
                torch.from_numpy(vertices.astype(np.float32)).to(dev),
                torch.from_numpy(faces).to(dev),
                torch.from_numpy(np.ascontiguousarray(colors, dtype=np.float32)).to(dev),
                bool(smooth),
            )
        )
        self._cache = None
        return self

    def add_trimesh(self, mesh: trimesh.Trimesh, color: ColorLike = (0.7, 0.7, 0.7), smooth: bool = True) -> Scene:
        """Add a :class:`trimesh.Trimesh` with a single colour."""
        return self.add_mesh(mesh.vertices, mesh.faces, color=color, smooth=smooth)

    def add_spheres(
        self,
        centers: np.ndarray,
        radius: float | np.ndarray,
        color: ColorLike = (0.9, 0.1, 0.1),
        subdivisions: int = 2,
    ) -> Scene:
        """Add spheres (point markers, e.g. contact targets).

        Args:
            centers: ``[N, 3]`` sphere centres.
            radius: scalar or ``[N]`` radii.
            color: RGB(A) colour shared by all spheres, or ``[N, 3|4]`` per-sphere colours.
            subdivisions: icosphere subdivision level (2 gives 320 triangles per sphere).
        """
        centers = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
        n = len(centers)
        if n == 0:
            return self
        unit_v, unit_f = _unit_sphere(subdivisions)
        radii = np.broadcast_to(np.asarray(radius, dtype=np.float64), (n,))
        verts = centers[:, None] + radii[:, None, None] * unit_v[None]
        faces = (unit_f[None] + len(unit_v) * np.arange(n)[:, None, None]).reshape(-1, 3)
        colors = _as_rgba(color)
        if colors.ndim == 2:
            colors = np.repeat(colors, len(unit_v), axis=0)
        else:
            colors = np.broadcast_to(colors, (n * len(unit_v), 4))
        return self.add_mesh(verts.reshape(-1, 3), faces, vertex_colors=colors, smooth=True)

    def add_segments(
        self,
        starts: np.ndarray,
        ends: np.ndarray,
        radius: float,
        color: ColorLike = (0.1, 0.3, 0.9),
        sections: int = 8,
        head: bool = False,
    ) -> Scene:
        """Add line segments as thin capped cylinders, optionally with a cone arrow head.

        Args:
            starts: ``[N, 3]`` segment start points.
            ends: ``[N, 3]`` segment end points.
            radius: cylinder radius in world units.
            color: RGB(A) colour shared by all segments.
            sections: number of sides of each cylinder.
            head: draw an arrow head (cone of radius ``2.5 * radius``, length ``6 * radius``,
                capped at half the segment) at ``ends``, e.g. for push directions.
        """
        starts = np.asarray(starts, dtype=np.float64).reshape(-1, 3)
        ends = np.asarray(ends, dtype=np.float64).reshape(-1, 3)
        if starts.shape != ends.shape:
            raise ValueError("starts and ends must have the same shape")
        if len(starts) == 0:
            return self
        shaft_ends = ends
        if head:
            axis = ends - starts
            length = np.linalg.norm(axis, axis=1, keepdims=True)
            head_len = np.minimum(6.0 * radius, 0.5 * length)
            shaft_ends = ends - axis / np.maximum(length, 1e-12) * head_len
        verts, faces = _cylinder_batch(starts, shaft_ends, radius, sections)
        if len(faces):
            self.add_mesh(verts, faces, color=color, smooth=False)
        if head:
            self._add_cones(shaft_ends, ends, 2.5 * radius, color, sections)
        return self

    def _add_cones(
        self, bases: np.ndarray, tips: np.ndarray, radius: float, color: ColorLike, sections: int
    ) -> None:
        verts, faces = _cylinder_batch(bases, tips, radius, sections)
        if len(faces) == 0:
            return
        stride = 2 * sections + 2
        verts = verts.reshape(-1, stride, 3)
        # Collapse the top ring onto the tip to turn every cylinder into a cone.
        verts[:, sections : 2 * sections] = verts[:, 2 * sections + 1 : 2 * sections + 2]
        self.add_mesh(verts.reshape(-1, 3), faces, color=color, smooth=False)

    # ------------------------------------------------------------------ rendering

    def _gather(self) -> tuple[torch.Tensor, ...]:
        """Concatenate all meshes (vertices, faces, colours, vertex/face normals, smooth flags).

        The result is cached until the geometry changes.
        """
        if self._cache is not None:
            return self._cache
        dev = self.device
        offset = 0
        faces, smooth = [], []
        for m in self._meshes:
            faces.append(m.faces + offset)
            smooth.append(torch.full((len(m.faces),), m.smooth, dtype=torch.bool, device=dev))
            offset += len(m.vertices)
        verts = torch.cat([m.vertices for m in self._meshes])
        cols = torch.cat([m.colors for m in self._meshes])
        f = torch.cat(faces)
        smooth_t = torch.cat(smooth)
        tri = verts[f]
        face_n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
        vert_n = torch.zeros_like(verts).index_add_(0, f.reshape(-1), face_n.repeat_interleave(3, dim=0))
        vert_n = vert_n / vert_n.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        face_n = face_n / face_n.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        self._cache = (verts, f, cols, vert_n, face_n, smooth_t)
        return self._cache

    def render(
        self,
        camera: Camera,
        width: int = 640,
        height: int = 480,
        ssaa: int = 2,
    ) -> np.ndarray:
        """Render the scene.

        Args:
            camera: viewing camera.
            width: output width in pixels.
            height: output height in pixels.
            ssaa: supersampling factor for anti-aliasing (render ``ssaa`` times larger and
                box-filter down); 1 disables it.

        Returns:
            ``[height, width, 3]`` uint8 RGB image.
        """
        ssaa = max(1, int(ssaa))
        rgb = self.render_tensor(camera, width * ssaa, height * ssaa)
        if ssaa > 1:
            rgb = torch.nn.functional.avg_pool2d(rgb.permute(2, 0, 1)[None], ssaa)[0].permute(1, 2, 0)
        return (rgb.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()

    def render_tensor(self, camera: Camera, width: int, height: int) -> torch.Tensor:
        """Render at exactly ``width x height`` (no anti-aliasing); float ``[H, W, 3]`` on device."""
        dev = self.device
        bg = torch.as_tensor(self.background, dtype=torch.float32, device=dev)
        out = bg.expand(height, width, 3).clone()
        if self.num_faces == 0:
            return out
        verts, faces, cols, vert_n, face_n, smooth = self._gather()
        rot = torch.as_tensor(camera.rotation, dtype=torch.float32, device=dev)
        eye = torch.as_tensor(camera.position, dtype=torch.float32, device=dev)
        cam = (verts - eye) @ rot.T
        f = camera.focal(height)
        z = cam[:, 2]
        screen = torch.stack(
            [f * cam[:, 0] / z + 0.5 * width, f * cam[:, 1] / z + 0.5 * height], dim=-1
        )
        coeffs = _edge_coefficients(screen, faces)
        valid = coeffs[1] & (z[faces] > camera.near).all(dim=1)

        alpha_face = cols[:, 3][faces].min(dim=1).values
        opaque = valid & (alpha_face >= 1.0 - 1e-6)
        transparent = valid & ~opaque

        shading = (verts, faces, cols, vert_n, face_n, smooth, cam, rot, z)
        key_o = _rasterize(screen, z, faces, coeffs[0], opaque, width, height)
        hit_o = key_o != _EMPTY_KEY
        if hit_o.any():
            pix = hit_o.nonzero()[:, 0]
            rgba = self._shade(pix, key_o[pix], coeffs[0], width, camera, shading)
            out.view(-1, 3)[pix] = rgba[:, :3]
        if transparent.any():
            key_t = _rasterize(screen, z, faces, coeffs[0], transparent, width, height)
            # Keep transparent fragments in front of the opaque surface only.
            hit_t = (key_t != _EMPTY_KEY) & ((key_t >> 32) < (key_o >> 32))
            if hit_t.any():
                pix = hit_t.nonzero()[:, 0]
                rgba = self._shade(pix, key_t[pix], coeffs[0], width, camera, shading)
                a = rgba[:, 3:4]
                flat = out.view(-1, 3)
                flat[pix] = a * rgba[:, :3] + (1.0 - a) * flat[pix]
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
        """RGBA ``[P, 4]`` of pixels ``pix`` covered by the faces encoded in ``key``."""
        verts, faces, cols, vert_n, face_n, smooth, cam, rot, z = shading
        face = (key & _FACE_MASK).to(torch.int64)
        px = (pix % width).to(torch.float32) + 0.5
        py = torch.div(pix, width, rounding_mode="floor").to(torch.float32) + 0.5
        bary = _barycentrics(coeffs[face], px, py)  # [P, 3] screen-space
        fv = faces[face]  # [P, 3]
        w = bary / z[fv]
        w = w / w.sum(dim=1, keepdim=True)  # perspective-correct
        color = (w[..., None] * cols[fv]).sum(dim=1)
        fn = face_n[face]
        n_smooth = (w[..., None] * vert_n[fv]).sum(dim=1)
        n = torch.where(smooth[face, None], n_smooth, fn)
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        # Two-sided lighting: orient normals towards the camera using the face normal.
        point = (w[..., None] * verts[fv]).sum(dim=1)
        eye = torch.as_tensor(camera.position, dtype=torch.float32, device=pix.device)
        to_eye = eye - point
        flip = ((fn * to_eye).sum(-1, keepdim=True) < 0).to(n.dtype)
        n = n * (1.0 - 2.0 * flip)
        if self.light_dir is None:
            light = to_eye / to_eye.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        else:
            ld = torch.as_tensor(self.light_dir, dtype=torch.float32, device=pix.device)
            light = (ld / ld.norm()).expand_as(n)
        lambert = (n * light).sum(-1, keepdim=True).clamp_min(0.0)
        rgb = color[:, :3] * (self.ambient + self.diffuse * lambert)
        return torch.cat([rgb, color[:, 3:4]], dim=1)


def _edge_coefficients(screen: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-face affine barycentric functions ``b_k(x, y) = A_k x + B_k y + C_k``.

    Returns:
        ``coeffs [F, 3, 3]`` (rows ``k``, columns ``(A, B, C)``) and a bool ``[F]`` mask of
        faces with non-negligible screen-space area. Winding-independent.
    """
    p = screen[faces]  # [F, 3, 2]
    x, y = p[..., 0], p[..., 1]
    # b_k is the signed area of (p, p_{k+1}, p_{k+2}) over the face's signed area.
    x1, y1 = x.roll(-1, dims=1), y.roll(-1, dims=1)
    x2, y2 = x.roll(-2, dims=1), y.roll(-2, dims=1)
    a = y1 - y2
    b = x2 - x1
    c = x1 * y2 - x2 * y1
    area = c.sum(dim=1, keepdim=True)  # twice the signed area
    good = area[:, 0].abs() > 1e-9
    area = torch.where(good[:, None], area, torch.ones_like(area))
    return torch.stack([a, b, c], dim=-1) / area[..., None], good & torch.isfinite(area[:, 0])


def _barycentrics(coeffs: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    """Evaluate ``coeffs [P, 3, 3]`` at points ``(px, py) [P]`` -> ``[P, 3]``."""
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
    """Z-buffer of the faces selected by ``mask``.

    Returns:
        int64 ``[H * W]`` keys ``(float32 bits of view depth) << 32 | face id``; empty pixels
        hold ``int64 max``. Positive float32 bit patterns order like the floats, so the
        ``amin`` reduction keeps the nearest face.
    """
    dev = screen.device
    zbuf = torch.full((height * width,), _EMPTY_KEY, dtype=torch.int64, device=dev)
    ids = mask.nonzero()[:, 0]
    if len(ids) == 0:
        return zbuf
    p = screen[faces[ids]]  # [N, 3, 2]
    lo = p.amin(dim=1)
    hi = p.amax(dim=1)
    # Pixel j is covered only if its centre j + 0.5 lies in [lo, hi]; clip to the image.
    x0 = torch.ceil(lo[:, 0] - 0.5).clamp_min(0)
    y0 = torch.ceil(lo[:, 1] - 0.5).clamp_min(0)
    x1 = torch.floor(hi[:, 0] - 0.5).clamp_max(width - 1)
    y1 = torch.floor(hi[:, 1] - 0.5).clamp_max(height - 1)
    bw = (x1 - x0 + 1).clamp_min(0).to(torch.int64)
    bh = (y1 - y0 + 1).clamp_min(0).to(torch.int64)
    on_screen = (bw > 0) & (bh > 0)
    ids, bw, bh = ids[on_screen], bw[on_screen], bh[on_screen]
    x0 = x0[on_screen].to(torch.int64)
    y0 = y0[on_screen].to(torch.int64)
    if len(ids) == 0:
        return zbuf
    counts = bw * bh
    inv_z = 1.0 / z[faces[ids]]  # [N, 3], affine in screen space
    tri_coeffs = coeffs[ids]
    ends = torch.cumsum(counts, 0).cpu()
    # Chunk boundaries so that each chunk holds at most _MAX_PAIRS pairs (or one face).
    bounds = [0]
    while bounds[-1] < len(ids):
        start = bounds[-1]
        base = 0 if start == 0 else int(ends[start - 1])
        stop = int(torch.searchsorted(ends, base + _MAX_PAIRS, right=True))
        bounds.append(max(stop, start + 1))
    for s, e in zip(bounds[:-1], bounds[1:], strict=True):
        c = counts[s:e]
        total = int(ends[e - 1]) - (0 if s == 0 else int(ends[s - 1]))
        local_face = torch.repeat_interleave(torch.arange(e - s, device=dev), c, output_size=total)
        first = torch.cumsum(c, 0) - c
        local = torch.arange(total, device=dev) - first[local_face]
        wpair = bw[s:e][local_face]
        px = x0[s:e][local_face] + local % wpair
        py = y0[s:e][local_face] + torch.div(local, wpair, rounding_mode="floor")
        bary = _barycentrics(
            tri_coeffs[s:e][local_face], px.to(torch.float32) + 0.5, py.to(torch.float32) + 0.5
        )
        inside = (bary >= -1e-6).all(dim=1)
        bary, local_face, px, py = bary[inside], local_face[inside], px[inside], py[inside]
        depth = 1.0 / (bary * inv_z[s:e][local_face]).sum(dim=1)
        ok = depth > 0
        depth, local_face, px, py = depth[ok], local_face[ok], px[ok], py[ok]
        key = (depth.view(torch.int32).to(torch.int64) << 32) | ids[s:e][local_face]
        zbuf.scatter_reduce_(0, py * width + px, key, reduce="amin")
    return zbuf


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
    """Tile uint8 RGB images side by side (or on a grid) with a title strip above each.

    Panels of different sizes are top-left aligned in cells of the largest panel size.

    Args:
        images: ``[H_i, W_i, 3]`` uint8 panels.
        titles: optional title per panel (``None`` entries or no titles skip the strip).
        ncols: panels per row (default: all in one row).
        title_height: height in pixels of the title strip (0 disables it).
        gap: spacing in pixels between panels and around the border.
        background: RGB colour of the canvas.
        text_color: RGB colour of the titles.
        font_size: title font size (PIL's default font).

    Returns:
        ``[H, W, 3]`` uint8 canvas.
    """
    from PIL import Image, ImageDraw, ImageFont

    if len(images) == 0:
        raise ValueError("no panels to compose")
    if titles is not None and len(titles) != len(images):
        raise ValueError("titles and images differ in length")
    has_titles = titles is not None and any(t for t in titles) and title_height > 0
    strip = title_height if has_titles else 0
    ncols = len(images) if ncols is None else max(1, int(ncols))
    nrows = math.ceil(len(images) / ncols)
    cell_h = max(im.shape[0] for im in images)
    cell_w = max(im.shape[1] for im in images)
    height = gap + nrows * (strip + cell_h + gap)
    width = gap + ncols * (cell_w + gap)
    canvas = Image.new("RGB", (width, height), tuple(background))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:  # Pillow < 10.1 has a fixed-size default font
        font = ImageFont.load_default()
    for k, im in enumerate(images):
        im = np.asarray(im)
        if im.ndim == 2:
            im = np.repeat(im[..., None], 3, axis=-1)
        r, c = divmod(k, ncols)
        x = gap + c * (cell_w + gap)
        y = gap + r * (strip + cell_h + gap)
        if strip and titles[k]:
            text = str(titles[k])
            box = draw.textbbox((0, 0), text, font=font)
            tx = x + max(0, (im.shape[1] - (box[2] - box[0])) // 2)
            ty = y + max(0, (strip - (box[3] - box[1])) // 2) - box[1]
            draw.text((tx, ty), text, fill=tuple(text_color), font=font)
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
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.fromarray(np.ascontiguousarray(image[..., :3]).astype(np.uint8))
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()
    ImageDraw.Draw(canvas).text(xy, text, fill=tuple(color), font=font)
    return np.asarray(canvas)
