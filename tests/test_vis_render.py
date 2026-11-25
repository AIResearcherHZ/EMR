"""Tests for extreme_motion_retargeting.vis.render (torch z-buffer rasterizer) and extreme_motion_retargeting.vis.video."""

import importlib.util

import numpy as np
import pytest
import torch
import trimesh

from extreme_motion_retargeting.vis.render import Camera, Scene, compose_panels, draw_text, frame_points, look_at
from extreme_motion_retargeting.vis.video import pad_to_even, write_gif, write_mp4

HAS_FFMPEG = importlib.util.find_spec("imageio_ffmpeg") is not None


def _identity_camera(fov_y: float = 90.0) -> Camera:
    """Camera at the origin whose axes are the world axes (x right, y down, z forward)."""
    return Camera(np.eye(3), np.zeros(3), fov_y=fov_y)


def _unlit_scene(device: str = "cpu") -> Scene:
    """Black background, pure ambient light: pixels show the raw mesh colour."""
    return Scene(background=(0.0, 0.0, 0.0), ambient=1.0, diffuse=0.0, device=device)


def _unproject(uv: np.ndarray, z: float, size: int) -> np.ndarray:
    """World points at depth ``z`` projecting to pixel coords ``uv`` (identity camera, 90 deg)."""
    f = size / 2.0
    uv = np.asarray(uv, dtype=np.float64)
    return np.column_stack([(uv[:, 0] - size / 2) / f * z, (uv[:, 1] - size / 2) / f * z, np.full(len(uv), z)])


def test_single_triangle_covers_expected_pixels():
    size = 20
    # Image-space right triangle; edges avoid pixel centres so coverage is unambiguous.
    uv = np.array([[2.0, 2.0], [18.3, 2.0], [2.0, 18.3]])
    scene = _unlit_scene().add_mesh(_unproject(uv, 2.0, size), [[0, 1, 2]], color=(1.0, 1.0, 1.0))
    img = scene.render(_identity_camera(), size, size, ssaa=1)
    jj, ii = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    expected = (jj >= 2.0) & (ii >= 2.0) & (jj + ii <= 20.3)
    assert img.shape == (size, size, 3) and img.dtype == np.uint8
    np.testing.assert_array_equal(img[..., 0] == 255, expected)
    np.testing.assert_array_equal(img[..., 0] == 0, ~expected)


@pytest.mark.parametrize("near_first", [True, False])
def test_zbuffer_near_triangle_hides_far_one(near_first):
    size = 32
    uv = np.array([[4.1, 4.1], [28.3, 4.1], [16.2, 28.3]])
    near = (_unproject(uv, 1.0, size), (1.0, 0.0, 0.0))
    far = (_unproject(uv[:, ::-1], 3.0, size), (0.0, 1.0, 0.0))  # different shape, overlapping
    scene = _unlit_scene()
    for verts, color in (near, far) if near_first else (far, near):
        scene.add_mesh(verts, [[0, 1, 2]], color=color)
    img = scene.render(_identity_camera(), size, size, ssaa=1)
    assert tuple(img[12, 16]) == (255, 0, 0)
    assert (img[..., 1] == 255).any()  # the far triangle is visible where it is not covered
    assert not ((img[..., 0] > 0) & (img[..., 1] > 0)).any()


def test_unit_sphere_renders_as_centred_disc():
    size, dist, fov = 200, 4.0, 40.0
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    scene = _unlit_scene().add_mesh(sphere.vertices, sphere.faces, color=(1.0, 1.0, 1.0))
    camera = look_at((0.0, 0.0, -dist), (0.0, 0.0, 0.0), up=(0.0, -1.0, 0.0), fov_y=fov)
    mask = scene.render(camera, size, size, ssaa=1)[..., 0] > 127
    focal = 0.5 * size / np.tan(np.radians(fov) / 2)
    radius = focal / np.sqrt(dist**2 - 1.0)  # silhouette of a sphere seen from distance dist
    assert mask.sum() == pytest.approx(np.pi * radius**2, rel=0.02)
    ii, jj = np.nonzero(mask)
    assert jj.mean() + 0.5 == pytest.approx(size / 2, abs=0.5)
    assert ii.mean() + 0.5 == pytest.approx(size / 2, abs=0.5)
    assert (jj.max() - jj.min() + 1) == pytest.approx(2 * radius, abs=2.0)


def _two_quads(scene: Scene, tilt_deg: float) -> Scene:
    """Quad facing the camera on the left (x < 0) and a quad tilted about y on the right."""
    faces = [[0, 1, 2], [0, 2, 3]]
    flat = np.array([[-1.0, -0.5, 0.0], [-0.1, -0.5, 0.0], [-0.1, 0.5, 0.0], [-1.0, 0.5, 0.0]])
    c, s = np.cos(np.radians(tilt_deg)), np.sin(np.radians(tilt_deg))
    local = np.array([[0.1, -0.5, 0.0], [1.0, -0.5, 0.0], [1.0, 0.5, 0.0], [0.1, 0.5, 0.0]])
    x = local[:, 0] - 0.55
    tilted = np.column_stack([0.55 + c * x, local[:, 1], s * x])
    scene.add_mesh(flat + [0.0, 0.0, 3.0], faces, color=(1.0, 1.0, 1.0), smooth=False)
    scene.add_mesh(tilted + [0.0, 0.0, 3.0], faces, color=(1.0, 1.0, 1.0), smooth=False)
    return scene


def test_shading_brighter_towards_light():
    camera = _identity_camera(fov_y=60.0)
    # Headlight (light at the camera): the quad facing the camera is lit almost fully (the
    # pixel is slightly off-axis), the 60-degree one at about cos(60) = 0.5.
    scene = _two_quads(Scene(background=(0, 0, 0), ambient=0.2, diffuse=0.8, device="cpu"), 60.0)
    img = scene.render(camera, 64, 48, ssaa=1).astype(float)
    left, right = img[24, 24, 0], img[24, 40, 0]
    assert left > 245.0
    assert right < left - 40.0
    # Fixed light towards -z (towards the camera): the same ordering, two-sided normals.
    scene = _two_quads(
        Scene(background=(0, 0, 0), ambient=0.2, diffuse=0.8, light_dir=(0.0, 0.0, -1.0), device="cpu"), 60.0
    )
    img2 = scene.render(camera, 64, 48, ssaa=1).astype(float)
    assert img2[24, 24, 0] > img2[24, 40, 0] + 40.0
    # Light from behind the surfaces (seen from the front): ambient only.
    scene = _two_quads(
        Scene(background=(0, 0, 0), ambient=0.2, diffuse=0.8, light_dir=(0.0, 0.0, 1.0), device="cpu"), 0.0
    )
    img3 = scene.render(camera, 64, 48, ssaa=1).astype(float)
    assert img3[24, 24, 0] == pytest.approx(0.2 * 255, abs=1.0)


def test_vertex_colors_spheres_segments_and_transparency():
    size = 64
    uv = np.array([[0.0, 0.0], [64.0, 0.0], [64.0, 64.0], [0.0, 64.0]])
    verts = _unproject(uv, 4.0, size)
    vc = np.array([[1.0, 0, 0], [1.0, 0, 0], [0, 0, 1.0], [0, 0, 1.0]])
    scene = _unlit_scene().add_mesh(verts, [[0, 1, 2], [0, 2, 3]], vertex_colors=vc)
    img = scene.render(_identity_camera(), size, size, ssaa=1)
    assert img[1, 32, 0] > 240 and img[62, 32, 2] > 240  # top red, bottom blue
    scene.add_spheres([[0.0, 0.0, 2.0]], radius=0.1, color=[[0, 255, 0]])
    scene.add_segments([[-0.5, 0.5, 2.0]], [[0.5, 0.5, 2.0]], radius=0.05, color=(1, 1, 1), head=True)
    img = scene.render(_identity_camera(), size, size, ssaa=1)
    assert tuple(img[32, 32]) == (0, 255, 0)
    assert tuple(img[40, 32]) == (255, 255, 255)
    # A half-transparent white quad in front blends 50/50 with what is behind it.
    scene.add_mesh(_unproject(uv, 1.0, size), [[0, 1, 2], [0, 2, 3]], color=(1.0, 1.0, 1.0, 0.5))
    img = scene.render(_identity_camera(), size, size, ssaa=1).astype(int)
    assert tuple(img[32, 32]) == pytest.approx((128, 255, 128), abs=1)


def test_frame_points_keeps_points_in_view():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(500, 3)) * [0.1, 0.05, 0.02] + [0.3, -0.2, 0.8]
    camera = frame_points(points, view_dir=(1.0, 0.5, -0.5), aspect=640 / 480)
    uv = camera.project(points, 640, 480)
    assert (uv[:, 0] > 0).all() and (uv[:, 0] < 640).all()
    assert (uv[:, 1] > 0).all() and (uv[:, 1] < 480).all()
    np.testing.assert_allclose(camera.forward, np.array([1.0, 0.5, -0.5]) / np.sqrt(1.5))
    img = Scene(device="cpu").add_spheres(points[:20], 0.01).render(camera, 64, 48)
    assert img.shape == (48, 64, 3)


def test_compose_panels_sizes():
    a = np.zeros((30, 40, 3), dtype=np.uint8)
    b = np.full((30, 40, 3), 200, dtype=np.uint8)
    row = compose_panels([a, b], titles=["human", "robot"], title_height=24, gap=4)
    assert row.shape == (4 + 24 + 30 + 4, 4 + 40 + 4 + 40 + 4, 3)
    np.testing.assert_array_equal(row[28:58, 48:88], b)
    assert (row[4:28, 4:44] < 255).any()  # title text was drawn
    column = compose_panels([a, b, a], ncols=1, gap=0)
    assert column.shape == (90, 40, 3)
    assert draw_text(a, "t = 0.00 s").shape == a.shape


def test_video_writers(tmp_path):
    frames = [np.full((31, 41, 3), 20 * k, dtype=np.uint8) for k in range(5)]
    assert pad_to_even(frames[0]).shape == (32, 42, 3)
    gif = write_gif(tmp_path / "out" / "clip.gif", frames, fps=10)
    from PIL import Image

    with Image.open(gif) as im:
        assert im.n_frames == 5
    with pytest.raises(ValueError):
        write_gif(tmp_path / "bad.gif", [frames[0], np.zeros((8, 8, 3), np.uint8)])
    if not HAS_FFMPEG:
        pytest.skip("imageio_ffmpeg not installed (uv sync --extra vis)")
    mp4 = write_mp4(tmp_path / "out" / "clip.mp4", iter(frames), fps=10)
    assert mp4.exists() and mp4.stat().st_size > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_matches_cpu():
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    box = trimesh.creation.box(extents=(0.04, 0.02, 0.08))
    images = []
    for device in ("cpu", "cuda"):
        scene = Scene(device=device)
        scene.add_mesh(sphere.vertices, sphere.faces, color=(0.8, 0.6, 0.5))
        scene.add_mesh(box.vertices + [0.05, 0.0, 0.0], box.faces, color=(0.3, 0.4, 0.9), smooth=False)
        scene.add_spheres([[0.0, -0.06, 0.0]], 0.01, color=(0.1, 0.8, 0.1))
        camera = frame_points(np.vstack([sphere.vertices, box.vertices + [0.05, 0, 0]]), view_dir=(0.2, 1.0, -0.4))
        images.append(scene.render(camera, 160, 120, ssaa=2).astype(int))
    diff = np.abs(images[0] - images[1])
    assert (diff <= 2).mean() > 0.995
    assert diff.mean() < 0.5
