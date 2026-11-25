"""Humanoid videos (vis/robot.py, scripts/visualize/locomotion.py): the visual-mesh view (default) and
the evaluation-geometry view (``--collision``). Needs MuJoCo (optional ``eval`` extra) and the
robot assets."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from extreme_motion_retargeting import paths

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
HAS_FFMPEG = importlib.util.find_spec("imageio_ffmpeg") is not None
MODELS = {"unitree_g1": "robots/unitree_g1/g1_29dof_rev_1_0.xml", "unitree_h2": "robots/unitree_h2/H2.urdf"}


@pytest.fixture(scope="module", params=sorted(MODELS))
def model(request):
    if not HAS_MUJOCO or not (paths.ASSETS_DIR / MODELS[request.param]).is_file():
        pytest.skip("mujoco or robot assets missing")
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    return MjRobotModel(request.param)


def _standing(model, t: int = 2):
    n = len(model.joint_names)
    root = np.tile([0.0, 0.0, model.config.default_base_height], (t, 1))
    return root, np.tile([1.0, 0.0, 0.0, 0.0], (t, 1)), np.zeros((t, n))


def test_visual_view_draws_every_visual_link(model):
    """The default view draws the visual meshes (with their own triangles) of every link, the
    visual-only ones and the feet included; the collision view draws the evaluation geometry."""
    from extreme_motion_retargeting.vis.robot import RobotRenderer

    m = model.model
    vis = RobotRenderer(model, 64, 48)
    assert vis.view == "visual"
    drawn = {g for g, _, _ in vis.geoms}
    assert drawn == {g for g in model.visual_geoms if m.geom_rgba[g, 3] > 0}
    bodies = {m.body(int(m.geom_bodyid[g])).name for g in drawn}
    assert set(model.config.link_names) <= bodies  # every link, H2's visual-only links and the feet included
    for g, v, f in vis.geoms:
        mid = int(m.geom_dataid[g])
        assert len(f) == m.mesh_facenum[mid] and len(v) == m.mesh_vertnum[mid]
    col = RobotRenderer(model, 64, 48, view="collision")
    assert {g for g, _, _ in col.geoms} == set(model.eval_geoms)
    with pytest.raises(ValueError):
        RobotRenderer(model, 64, 48, view="hulls")


def test_views_render_different_images(model):
    from extreme_motion_retargeting.vis.robot import RobotRenderer

    root, quat, q = _standing(model, 1)
    imgs = {}
    for view in ("visual", "collision"):
        (img,) = RobotRenderer(model, 96, 72, view=view).frames(root, quat, q)
        assert img.shape == (72, 96, 3) and img.dtype == np.uint8
        imgs[view] = img
    assert not np.array_equal(imgs["visual"], imgs["collision"])
    # the robot covers part of the image in both views (background and floor are light grey / white)
    for img in imgs.values():
        assert (img.max(axis=-1) < 150).mean() > 0.002


@pytest.mark.skipif(not HAS_FFMPEG, reason="imageio-ffmpeg not installed")
@pytest.mark.parametrize("flag", [[], ["--collision"]])
def test_script_writes_a_video_in_both_views(model, tmp_path, flag):
    from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult

    spec = importlib.util.spec_from_file_location("emr_scripts_visualize_locomotion",
                                                  paths.REPO_ROOT / "scripts" / "visualize" / "locomotion.py")
    vis_robot_motion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vis_robot_motion)
    root, quat, q = _standing(model, 3)
    res = LocomotionResult(robot=model.config.name, fps=30.0, q=np.c_[root, quat, q],
                           joint_names=list(model.joint_names))
    src = res.save(tmp_path / "clip.npz")
    out = tmp_path / "clip.mp4"
    assert vis_robot_motion.main(["--result", str(src), "--out", str(out), "--frames", "3", "--width", "64",
                                  "--height", "48", *flag]) == 0
    assert out.is_file() and out.stat().st_size > 0


@pytest.mark.skipif(not HAS_MUJOCO, reason="mujoco missing")
def test_floor_pattern_is_fixed_in_the_world():
    """Regression: tiles were coloured by their index in the patch, so the checkerboard flipped
    whenever the patch (which follows the root) moved by an odd number of tiles."""
    from extreme_motion_retargeting.vis.robot import _floor

    def colour_at(center, x, y):
        v, f, c = _floor(np.asarray(center, float))
        lo = v[f[:, 0]]  # first vertex of each quad's first triangle = its (x, y) corner
        k = np.flatnonzero((lo[:, 0] <= x) & (x < lo[:, 0] + 0.5) & (lo[:, 1] <= y) & (y < lo[:, 1] + 0.5))
        return c[f[k[0], 0], 0]

    for dx in (0.0, 0.5, 0.75, 1.0, 1.6):
        assert colour_at((dx, 0.3), 0.1, 0.2) == colour_at((0.0, 0.0), 0.1, 0.2)
        assert colour_at((dx, 0.3), 0.6, 0.2) != colour_at((dx, 0.3), 0.1, 0.2)
