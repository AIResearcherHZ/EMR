"""Locomotion evaluation: known-answer tests of the metric functions of EMR's locomotion evaluation
protocol and of the MuJoCo evaluation models of G1 and H2.

The metric functions are pure numpy; the model tests need the optional ``eval`` extra (MuJoCo)
and the robot assets, and are skipped without them.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr import paths
from emr.eval import locomotion

FPS = 30.0
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
needs_mujoco = pytest.mark.skipif(not HAS_MUJOCO, reason="mujoco not installed (optional 'eval' extra)")


def _assets(robot: str) -> bool:
    return (paths.ASSETS_DIR / {"unitree_g1": "robots/unitree_g1/g1_29dof_rev_1_0.xml",
                                "unitree_h2": "robots/unitree_h2/H2.urdf"}[robot]).is_file()


@pytest.fixture(scope="module", params=["unitree_g1", "unitree_h2"])
def model(request):
    if not HAS_MUJOCO:
        pytest.skip("mujoco not installed (optional 'eval' extra)")
    if not _assets(request.param):
        pytest.skip(f"{request.param} assets not fetched")
    from emr.eval.robot_model import MjRobotModel

    return MjRobotModel(request.param)


@pytest.fixture(scope="module")
def g1():
    if not HAS_MUJOCO or not _assets("unitree_g1"):
        pytest.skip("mujoco or G1 assets missing")
    from emr.eval.robot_model import MjRobotModel

    return MjRobotModel("unitree_g1")


def _zero_pose_sole_height(model, pelvis_z=1.0):
    n = len(model.joint_names)
    tr = model.run(np.array([[0.0, 0.0, pelvis_z]]), IDENTITY[None], np.zeros((1, n)), contacts=False)
    h, _ = locomotion.foot_lowest(tr.foot_points, tr.foot_radius)
    return float(h.min()) - pelvis_z


def _standing(model, t, sole_z, x=None):
    rel = _zero_pose_sole_height(model)
    root = np.zeros((t, 3))
    root[:, 2] = sole_z - rel
    if x is not None:
        root[:, 0] = x
    return root, np.tile(IDENTITY, (t, 1)), np.zeros((t, len(model.joint_names)))


# ------------------------------------------------------------------- MuJoCo models (floor)

def test_foot_penetration_2cm(model):
    root, quat, q = _standing(model, 5, -0.02)
    tr = model.run(root, quat, q)
    h, _ = locomotion.foot_lowest(tr.foot_points, tr.foot_radius)
    assert h.min() == pytest.approx(-0.02, abs=1e-9)
    pen = locomotion.penetration_stats(h)
    assert pen["max"] == pytest.approx(0.02, abs=1e-9) and pen["frac"] == 1.0
    assert tr.floor_pen_body.max() < 0.02  # only the feet reach 2 cm below the floor


def test_no_penetration_above_floor_and_no_self_collision_at_zero_pose(model):
    root, quat, q = _standing(model, 5, 0.01)
    tr = model.run(root, quat, q)
    h, _ = locomotion.foot_lowest(tr.foot_points, tr.foot_radius)
    assert locomotion.penetration_stats(h)["frac"] == 0.0
    assert tr.self_pen.max() == 0.0 and tr.floor_pen_body.max() == 0.0


@pytest.mark.parametrize("speed", [0.0, 0.25, 0.8])
def test_skating_known_speed(g1, speed):
    t = 40
    root, quat, q = _standing(g1, t, 0.005, x=speed * np.arange(t) / FPS)
    tr = g1.run(root, quat, q, contacts=False)
    h, idx = locomotion.foot_lowest(tr.foot_points, tr.foot_radius)
    v = locomotion.sole_point_speed(tr.foot_points, idx, FPS)
    robot = locomotion.skating(v, h < locomotion.ROBOT_CONTACT_HEIGHT)
    assert robot["contact_frac"] == 1.0 and robot["mean"] == pytest.approx(speed, abs=1e-9)
    assert locomotion.skating(v, np.ones_like(h, dtype=bool))["mean"] == pytest.approx(speed, abs=1e-9)


def test_skating_ignores_swing(g1):
    t = 40
    root, quat, q = _standing(g1, t, 0.10, x=2.0 * np.arange(t) / FPS)
    tr = g1.run(root, quat, q, contacts=False)
    h, idx = locomotion.foot_lowest(tr.foot_points, tr.foot_radius)
    v = locomotion.sole_point_speed(tr.foot_points, idx, FPS)
    assert locomotion.skating(v, h < locomotion.ROBOT_CONTACT_HEIGHT)["contact_frac"] == 0.0


def test_floating(g1):
    root, quat, q = _standing(g1, 10, 0.05)
    tr = g1.run(root, quat, q, contacts=False)
    h, _ = locomotion.foot_lowest(tr.foot_points, tr.foot_radius)
    fl = locomotion.floating(h, np.ones_like(h, dtype=bool), locomotion.FLOAT_HEIGHT)
    assert fl["mean"] == pytest.approx(0.05, abs=1e-9) and fl["frac"] == 1.0


def test_g1_model_collision_and_evaluation_geometry(g1):
    """Sole spheres, self-collision filter and limits of the G1 MJCF on its collision geoms (the bench_*
    geometry), and the true foot (the visual foot mesh) as the evaluation's sole geometry."""
    assert g1.foot_links == ("left_ankle_roll_link", "right_ankle_roll_link")
    np.testing.assert_allclose(g1.bench_foot_radius, 0.005)
    assert g1.bench_foot_radius.shape == (2, 4)
    assert g1.tree_distance == 2
    names = g1.excluded_pair_names(bench=True)
    assert ("left_hip_pitch_link", "left_hip_yaw_link") in names  # two joints apart
    assert ("left_elbow_link", "torso_link") not in names
    assert set(names) <= set(g1.excluded_pair_names())
    kp = g1.zero_pose_keypoints()
    n = len(g1.joint_names)
    tr = g1.run(np.array([[0.0, 0.0, 0.793]]), IDENTITY[None], np.zeros((1, n)), contacts=False)
    # The lowest sole sphere point sits 1.1 mm above the floor with the base at the default 0.793 m,
    # the visual foot mesh reaches 0.41 mm lower.
    bench, _ = locomotion.foot_lowest(tr.bench_foot_points, tr.bench_foot_radius)
    true, _ = locomotion.foot_lowest(tr.foot_points, tr.foot_radius)
    assert bench.min() == pytest.approx(0.0011362, abs=1e-6)
    assert true.min() == pytest.approx(0.0011362 - 0.000409, abs=2e-6)
    assert kp["l_ankle"][2] == pytest.approx(0.0361362, abs=1e-6)
    m = g1.model
    for s, link in enumerate(g1.foot_links):
        (g,) = g1.foot_geoms[s]
        assert m.body(int(m.geom_bodyid[g])).name == link and g in g1.visual_geoms
        assert np.all(tr.foot_points[0, s][np.isfinite(tr.foot_radius[s])][:, 0] != 0)


@pytest.mark.parametrize("robot, links", [
    ("unitree_g1", {"left_ankle_roll_link", "right_ankle_roll_link", "waist_yaw_link", "waist_roll_link"}),
    ("unitree_h2", {"left_hip_pitch_link", "right_hip_pitch_link", "left_ankle_roll_link", "right_ankle_roll_link",
                    "waist_yaw_link", "waist_roll_link", "head_pitch_link", "left_wrist_roll_link",
                    "right_wrist_roll_link", "left_wrist_pitch_link", "right_wrist_pitch_link",
                    "left_hip_roll_link", "right_hip_roll_link"}),
])
def test_visual_supplement_covers_links_without_collision_geometry(robot, links):
    """The evaluation geometry adds the visual meshes of the links whose collision geometry is
    missing or only spheres; they collide with the floor (and each other) as convex hulls."""
    if not HAS_MUJOCO or not _assets(robot):
        pytest.skip("mujoco or assets missing")
    import mujoco

    from emr.eval.robot_model import MjRobotModel, world_points

    model = MjRobotModel(robot)
    m, d = model.model, model.data
    assert model.geometry == "visual_supplement"
    sup = set(model.geoms.supplement)
    assert {m.body(int(m.geom_bodyid[g])).name for g in sup} == links
    assert sup <= set(model.visual_geoms) and not sup & set(model.collision_geoms)
    assert set(model.eval_geoms) == set(model.collision_geoms) | sup
    # Lower the robot until a supplemented visual mesh (the left wrist / waist link) is 5 mm below the floor:
    # MuJoCo reports that geom's floor contact at -5 mm.
    target = next(g for g in sorted(sup) if m.body(int(m.geom_bodyid[g])).name.startswith(("left_wrist", "waist")))
    n = len(model.joint_names)
    quat = Rotation.from_euler("x", 90, degrees=True).as_quat(scalar_first=True)  # lying on the left side
    model.set_qpos(np.zeros(3), quat, np.zeros(n))
    low = float(world_points(m, d, target)[0][:, 2].min())
    model.set_qpos(np.array([0.0, 0.0, -low - 0.005]), quat, np.zeros(n))
    mujoco.mj_collision(m, d)
    depth = [-c.dist for c in d.contact[:d.ncon] if {int(c.geom1), int(c.geom2)} & {target}
             and {int(c.geom1), int(c.geom2)} & model.floor_geoms]
    assert depth and max(depth) == pytest.approx(0.005, abs=1e-6)


@needs_mujoco
def test_supplement_links_add_visual_meshes_next_to_collision_geometry():
    """``evaluation.supplement_links`` adds a link's visual meshes even when it has collision geometry
    (LimX Oli's feet: a thin sole box); other links keep the default rule (spheres only or nothing)."""
    import mujoco

    from emr.eval.robot_model import supplement_geoms

    m = mujoco.MjModel.from_xml_string("""
    <mujoco><asset><mesh name="m" vertex="0 0 0  .1 0 0  0 .1 0  0 0 .1"/></asset><worldbody>
      <body name="foot"><geom name="box" type="box" size=".1 .05 .01"/>
        <geom name="foot_vis" type="mesh" mesh="m" contype="0" conaffinity="0"/></body>
      <body name="hand"><geom name="cap" type="capsule" size=".02 .05"/>
        <geom name="hand_vis" type="mesh" mesh="m" contype="0" conaffinity="0"/></body>
      <body name="toe"><geom name="ball" type="sphere" size=".01"/>
        <geom name="toe_vis" type="mesh" mesh="m" contype="0" conaffinity="0"/></body>
    </worldbody></mujoco>""")
    visual = [m.geom(n).id for n in ("foot_vis", "hand_vis", "toe_vis")]

    def names(geoms: list[int]) -> list[str]:
        return [m.geom(g).name for g in geoms]

    assert names(supplement_geoms(m, visual, "visual_supplement")) == ["toe_vis"]
    assert names(supplement_geoms(m, visual, "visual_supplement", ("foot",))) == ["foot_vis", "toe_vis"]
    assert supplement_geoms(m, visual, "collision", ("foot",)) == []
    with pytest.raises(ValueError, match="not bodies"):
        supplement_geoms(m, visual, "visual_supplement", ("left_foot",))


def test_bench_metrics_equal_the_collision_geometry(model):
    """bench_* fields equal the main fields of a model built on the collision geoms with the
    collision geoms' own sole points, so the collision-geometry numbers stay available."""
    from emr.eval.robot_model import MjRobotModel

    bench = MjRobotModel(model.config, geometry="collision", foot_geometry="collision")
    assert bench.eval_geoms == bench.collision_geoms == model.collision_geoms
    rng = np.random.default_rng(5)
    t, n = 12, len(model.joint_names)
    q = rng.uniform(model.limits[:, 0], model.limits[:, 1], size=(t, n)) * 0.8
    root = np.c_[np.zeros((t, 2)), np.linspace(0.3, 0.9, t) * model.config.default_base_height]
    quat = Rotation.from_euler("xyz", rng.normal(scale=0.6, size=(t, 3))).as_quat(scalar_first=True)
    a, b = model.run(root, quat, q), bench.run(root, quat, q)
    np.testing.assert_array_equal(a.bench_floor_pen_body, b.floor_pen_body)
    np.testing.assert_array_equal(a.bench_self_pen, b.self_pen)
    np.testing.assert_array_equal(a.bench_foot_points, b.foot_points)
    assert a.bench_self_pairs == b.self_pairs
    assert (a.floor_pen_body >= 0).all() and a.floor_pen_body.max() > 0
    contact = np.ones((t, 2), dtype=bool)
    row_a, _ = locomotion.contact_metrics(
        a.bench_foot_points,
        a.bench_foot_radius,
        a.bench_floor_pen_body,
        a.bench_self_pen,
        a.bench_self_pairs,
        contact,
        FPS,
    )
    row_b, _ = locomotion.contact_metrics(
        b.foot_points, b.foot_radius, b.floor_pen_body, b.self_pen, b.self_pairs, contact, FPS
    )
    assert row_a.keys() == row_b.keys()
    np.testing.assert_array_equal([row_a[k] for k in row_a], [row_b[k] for k in row_a])


def test_robot_keypoints_match_frax_forward_kinematics(model):
    """The MuJoCo evaluation model and the frax model of the same config agree on the link frames
    (to 1 micrometre: G1's MJCF stores its body quaternions with 6 digits)."""
    pytest.importorskip("frax")
    from emr.robots.humanoid import load_humanoid

    frax_model = load_humanoid(model.config.name, spheres="none")
    rng = np.random.default_rng(3)
    q = rng.uniform(model.limits[:, 0], model.limits[:, 1]) * 0.7
    quat = Rotation.from_euler("xyz", [0.2, -0.1, 0.7]).as_quat(scalar_first=True)
    root = np.array([0.3, -0.2, 0.9])
    tr = model.run(root[None], quat[None], q[None], contacts=False)
    tfs = np.asarray(frax_model.robot.joint_to_world_transforms(np.r_[root, quat, q]))
    for name, body in model.keypoint_bodies.items():
        np.testing.assert_allclose(
            tr.keypoints[name][0], tfs[frax_model.link_joint_index(body), :3, 3], atol=1e-6, err_msg=name
        )
    np.testing.assert_allclose(tr.pelvis_rot[0], tfs[frax_model.link_joint_index("pelvis"), :3, :3], atol=1e-9)


def test_floor_points_bound_the_true_foot_from_below(model):
    """The committed sphere YAML lists floor points for both feet: vertices of the evaluation's sole
    geometry (G1: the visual foot mesh, H2: the foot mesh) whose lowest point is within 1.1 mm of
    the foot's lowest point in every orientation."""
    import yaml

    from emr.eval.robot_model import collision_parts
    from emr.robots.humanoid import resolve_sphere_source

    cfg = model.config
    data = yaml.safe_load(resolve_sphere_source(cfg.collision_spheres["fitted"]).read_text(encoding="utf-8"))
    rng = np.random.default_rng(11)
    rots = Rotation.random(2000, random_state=rng).as_matrix()
    for link in model.foot_links:
        (part,) = collision_parts(
            model.model, (link,), cfg.root_link, geoms=model.foot_geom_ids(link, model.foot_geometry)
        )[link]
        pts = np.array(data["floor_points"][link])
        dist = np.linalg.norm(pts[:, None] - part.vertices[None], axis=-1).min(axis=1)
        assert dist.max() < 1e-6, link  # floor points are hull vertices of the true foot
        low_true = np.einsum("rij,pj->rpi", rots, part.vertices)[..., 2].min(axis=1)
        low_pts = np.einsum("rij,pj->rpi", rots, pts)[..., 2].min(axis=1)
        gap = low_pts - low_true
        assert gap.min() >= -2e-6 and gap.max() <= 0.0011, link  # the YAML keeps 6 digits (1 micrometre)
    paths.check_relative(data["meta"])


def test_fitted_spheres_cover_every_link_of_the_evaluation_geometry(model):
    """Every link with evaluation geometry (incl. the supplemented visual meshes) has spheres, and
    feet without floor points (none for G1 / H2 now) would be covered within 2 mm."""
    import yaml

    from emr.eval.robot_model import collision_parts
    from emr.geometry.sphere_fit import coverage_gap, union_surface_samples
    from emr.robots.humanoid import resolve_sphere_source

    cfg = model.config
    data = yaml.safe_load(resolve_sphere_source(cfg.collision_spheres["fitted"]).read_text(encoding="utf-8"))
    spheres = data["collision_spheres"]
    parts = collision_parts(model.model, cfg.link_names, cfg.root_link)
    assert set(parts) == set(spheres)
    assert data["meta"]["evaluation_geometry"] == model.geometry
    rng = np.random.default_rng(11)
    for link in parts:
        c = np.array([s["center"] for s in spheres[link]])
        r = np.array([s["radius"] for s in spheres[link]])
        pts = union_surface_samples(parts[link], 4000, rng)
        tol = 0.002 if data["meta"]["links"][link]["group"] == "foot" else 0.025
        assert coverage_gap(pts, c, r).max() <= tol, link


@pytest.mark.parametrize(
    "args, committed",
    [
        ([], "unitree_g1.yml"),
        (["--geometry", "collision", "--no-floor-points"], "unitree_g1_collision_geoms.yml"),
    ],
)
def test_fit_script_reproduces_the_committed_g1_sets(g1, tmp_path, args, committed):
    """scripts/setup/fit_collision_spheres.py derives G1's floor points from the visual foot mesh and fits
    the evaluation geometry; with ``--geometry collision --no-floor-points`` it gives back the
    ``fitted_collision_geoms`` set (4 sole spheres per foot, no floor points)."""
    import importlib.util

    import yaml

    spec = importlib.util.spec_from_file_location(
        "emr_scripts_setup_fit_collision_spheres", paths.REPO_ROOT / "scripts" / "setup" / "fit_collision_spheres.py"
    )
    fit_collision_spheres = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit_collision_spheres)
    out = tmp_path / "g1.yml"
    assert fit_collision_spheres.main(["--robot", "unitree_g1", "--out", str(out), *args]) == 0
    new = yaml.safe_load(out.read_text(encoding="utf-8"))
    ref = yaml.safe_load((paths.CONFIG_DIR / "robots" / "collision" / committed).read_text(encoding="utf-8"))
    assert new["collision_spheres"] == ref["collision_spheres"]
    assert new.get("floor_points") == ref.get("floor_points")
    feet = ("left_ankle_roll_link", "right_ankle_roll_link")
    if args:
        assert "floor_points" not in new and all(len(new["collision_spheres"][f]) == 4 for f in feet)
    else:
        assert set(new["floor_points"]) == set(feet) and "waist_yaw_link" in new["collision_spheres"]


# ----------------------------------------------------------------------- pure functions


def test_human_contact_labels():
    t = 60
    ankle = np.zeros((t, 2, 3))
    toe = np.zeros((t, 2, 3))
    ankle[..., 2], toe[..., 2] = 0.08, 0.02
    ankle[20:40, 1, 2] += 0.3
    toe[20:40, 1, 2] += 0.3
    ankle[:, 1, 0] = toe[:, 1, 0] = np.where((np.arange(t) >= 20) & (np.arange(t) < 40), 2.0 * np.arange(t) / FPS, 0.0)
    c = locomotion.human_foot_contacts(ankle, toe, FPS)
    assert c[:, 0].all()
    assert not c[22:38, 1].any()
    assert c[:15, 1].all() and c[45:, 1].all()


def test_joint_limit_known_exceedance():
    lim = np.array([[-1.0, 1.0], [0.0, 2.0]])
    q = np.array([[0.0, 1.0], [1.25, 1.0], [0.0, -0.1], [0.5, 0.5]])
    jl = locomotion.joint_limit_violation(q, lim)
    assert jl["max"] == pytest.approx(0.25) and jl["frac"] == pytest.approx(0.5) and jl["worst_joint"] == 0


def test_identical_limbs_zero_error():
    rng = np.random.default_rng(1)
    names = [
        "l_hip",
        "r_hip",
        "l_knee",
        "r_knee",
        "l_ankle",
        "r_ankle",
        "l_shoulder",
        "r_shoulder",
        "l_elbow",
        "r_elbow",
        "l_wrist",
        "r_wrist",
    ]
    rkp = {n: rng.normal(size=(5, 3)) for n in names}
    rrot = Rotation.random(5, random_state=2).as_matrix()
    k = 1.4
    hkp = {n: k * p + np.array([3.0, 1.0, 0.0]) for n, p in rkp.items()}
    for name, err in locomotion.limb_direction_errors(hkp, rkp).items():
        assert err.max() < 1e-5, name
    for name, err in locomotion.end_effector_errors(hkp, rrot, rkp, rrot, 1.0 / k).items():
        assert err.max() < 1e-9, name
    ro = locomotion.root_orientation_errors(rrot, rrot)
    assert ro["rot"].max() < 1e-5 and ro["heading"].max() < 1e-5


def test_known_limb_and_heading_error():
    assert locomotion.direction_angle_deg(np.array([[0.0, 0.0, -1.0]]), np.array([[1.0, 0.0, -1.0]]))[
        0
    ] == pytest.approx(45.0)
    r0 = np.eye(3)[None]
    r1 = Rotation.from_euler("z", 30, degrees=True).as_matrix()[None]
    ro = locomotion.root_orientation_errors(r0, r1)
    assert ro["rot"][0] == pytest.approx(30.0) and ro["heading"][0] == pytest.approx(30.0)
    assert ro["heading_offset_circmean"] == pytest.approx(30.0)


def test_root_trajectory_scaled_and_travel_scale():
    t = np.arange(10)[:, None]
    human = np.hstack([t * 0.10, t * 0.0]) + 5.0
    robot = np.hstack([t * 0.05, t * 0.0])
    assert locomotion.root_trajectory_error(human, robot, 0.5).max() == pytest.approx(0.0)
    assert locomotion.root_trajectory_error(human, robot, 1.0)[-1] == pytest.approx(0.45)
    s = np.linspace(0.0, 1.0, 20)
    h = np.stack([s, 0.5 * s], axis=1)
    assert locomotion.root_travel_scale(h, 0.8 * h + 3.0) == pytest.approx(0.8)
    assert np.isnan(locomotion.root_travel_scale(np.zeros((5, 2)), np.ones((5, 2))))


def test_scale_formula():
    rng = np.random.default_rng(4)
    zero = {
        n: rng.normal(size=3)
        for n in [
            "l_hip",
            "r_hip",
            "l_knee",
            "r_knee",
            "l_ankle",
            "r_ankle",
            "l_shoulder",
            "r_shoulder",
            "l_elbow",
            "r_elbow",
            "l_wrist",
            "r_wrist",
        ]
    }
    s, h, r = locomotion.human_to_robot_scale({k: 2.0 * v for k, v in zero.items()}, zero)
    assert s == pytest.approx(0.5) and h["total"] == pytest.approx(2 * r["total"])


def test_smoothness_known_jerk_and_velocity_limit():
    t = np.arange(60) / FPS
    q = np.tile((3.0 * t**3 / 6.0)[:, None], (1, 29))
    root = np.zeros((60, 3))
    root[:, 0] = 2.0 * t**3 / 6.0
    sm = locomotion.smoothness(q, root, np.broadcast_to(np.eye(3), (60, 3, 3)), FPS)
    assert sm["jjerk"] == pytest.approx(3.0, rel=1e-6) and sm["root_lin_jerk"] == pytest.approx(2.0, rel=1e-6)
    assert sm["root_ang_jerk"] == pytest.approx(0.0, abs=1e-9)
    vl = locomotion.velocity_limit_violation(
        np.tile((15.0 * np.arange(10) / FPS)[:, None], (1, 29)), np.full(29, 10.0), FPS
    )
    assert vl["frac"] == 1.0 and vl["max_ratio"] == pytest.approx(1.5)


def test_velocity_limit_tolerates_rounding_at_the_cap():
    """A joint driven exactly at its cap reads at the cap up to floating-point rounding: not a violation; above
    1 + VEL_LIMIT_TOL times the cap it is."""
    lim = np.full(29, 5.0)
    at_cap = np.tile((5.0 * (1.0 + 1e-9) * np.arange(10) / FPS)[:, None], (1, 29))
    assert locomotion.velocity_limit_violation(at_cap, lim, FPS)["frac"] == 0.0
    over = np.tile((5.0 * (1.0 + 10 * locomotion.VEL_LIMIT_TOL) * np.arange(10) / FPS)[:, None], (1, 29))
    assert locomotion.velocity_limit_violation(over, lim, FPS)["frac"] == 1.0


def test_paired_headings_lying_face_down():
    base = Rotation.from_euler("ZY", [40.0, 87.0], degrees=True)
    robot = base * Rotation.from_euler("y", 6.0, degrees=True)
    old = np.degrees(
        np.abs(
            locomotion.wrap_angle(
                locomotion.heading(robot.as_matrix()[None]) - locomotion.heading(base.as_matrix()[None])
            )
        )
    )
    assert old[0] == pytest.approx(180.0, abs=1e-6)
    assert locomotion.root_orientation_errors(base.as_matrix()[None], robot.as_matrix()[None])["heading"][0] < 1e-6
    up = Rotation.from_euler("z", -120.0, degrees=True).as_matrix()[None]
    assert locomotion.paired_headings(up, up)[0][0] == pytest.approx(locomotion.heading(up)[0])


def test_max_step_jerk_percentile_and_step_events():
    q = np.zeros((40, 2))
    q[20:, 1] = 0.5
    assert locomotion.max_joint_step(q) == pytest.approx(0.5)
    t = np.arange(60) / FPS
    q2 = np.stack([t**3, np.zeros_like(t)], axis=1)
    assert locomotion.jerk_percentile(q2, FPS, 99.9) == pytest.approx(6.0, rel=1e-6)
    q3 = np.zeros((1800, 3))
    q3[100:103, 0] = 2.0
    q3[500:, 2] = -1.0
    q3[900, 1] = 0.5
    ev = locomotion.joint_step_events(q3, FPS, np.radians(45.0), merge_gap=5)
    assert ev["frames"] == 3 and ev["events"] == 2 and ev["events_per_min"] == pytest.approx(2.0)
    assert ev["event_frames"] == [100, 500] and ev["worst_joint"] == 0


def test_cartesian_jerk_and_fast_motion_mask():
    t = np.arange(90) / FPS
    p = np.stack([np.sin(3 * t), np.cos(2 * t), 0.1 * t], axis=1)
    a = locomotion.cartesian_jerk_rms({"x": p}, FPS)
    assert a > 0 and locomotion.cartesian_jerk_rms({"x": 0.5 * p}, FPS) == pytest.approx(0.5 * a)
    n = 100
    kp = {k: np.zeros((n, 3)) for k in locomotion.HUMAN_KEYPOINTS["smplx"]}
    kp["l_wrist"][:, 0] = np.concatenate([np.zeros(80), np.linspace(0, 2, 20)])
    mask = locomotion.fast_motion_mask(kp, FPS, 0.1)
    assert mask.sum() >= 10 and not mask[:81].any()


def test_smplx_pelvis_axes():
    smplx_rest = np.stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]], axis=1).astype(float)
    np.testing.assert_allclose(smplx_rest @ locomotion.SMPLX_TO_PELVIS, np.eye(3), atol=1e-12)
    from emr.human.smplx import SMPLX_TO_WORLD

    np.testing.assert_allclose(SMPLX_TO_WORLD @ locomotion.SMPLX_TO_PELVIS, np.eye(3), atol=1e-12)


def test_summarize_pools_means_maxima_and_sums():
    rows = [
        {"limb_err_mean_deg": 1.0, "foot_pen_max_m": 0.002, "step_events": 1, "n_frames": 100},
        {"limb_err_mean_deg": 3.0, "foot_pen_max_m": 0.005, "step_events": 2, "n_frames": 300},
    ]
    s = locomotion.summarize(rows, ["limb_err_mean_deg", "foot_pen_max_m", "step_events"])
    assert s == {"limb_err_mean_deg": 2.0, "foot_pen_max_m": 0.005, "step_events": 3.0}
    assert locomotion.summarize(rows, ["limb_err_mean_deg"], weight="frames")["limb_err_mean_deg"] == pytest.approx(2.5)


def test_literature_penetration_jumps_limits_and_feasibility():
    d = locomotion.depth_over(np.array([0.0, 0.005, 0.012, 0.03]), locomotion.LIT_PEN)
    assert d["frac"] == pytest.approx(0.5) and d["depth"] == pytest.approx(0.021)
    assert locomotion.depth_over(np.zeros(3), locomotion.LIT_PEN) == {"frac": 0.0, "depth": 0.0}
    q = np.zeros((6, 2))
    q[2, 0] = 0.6  # 0 -> 0.6 (jump), 0.6 -> 0 (jump)
    q[5, 1] = 0.4
    np.testing.assert_array_equal(locomotion.joint_jump_frames(q, 0.5), [False, False, True, True, False, False])
    lim = np.array([[-1.0, 1.0], [0.0, 2.0]])
    ql = np.array([[0.0, 1.0], [0.96, 1.0], [0.0, 0.04], [0.0, 2.5], [-0.94, 1.0]])
    np.testing.assert_array_equal(locomotion.near_limit_frames(ql, lim, 0.05), [False, True, True, True, False])
    # central 98%: joint 0 within +-0.98, joint 1 within [0.02, 1.98]; speed within 0.98 * 3 rad/s
    qf = np.array([[0.0, 1.0], [0.97, 1.0], [0.99, 1.0], [0.97, 1.0], [0.97, 1.1]])
    ok = locomotion.feasible_frames(qf, lim, np.array([3.0, np.inf]), 10.0)
    np.testing.assert_array_equal(ok, [False, False, False, True, True])


def test_literature_position_errors_and_fidelity():
    rng = np.random.default_rng(3)
    names = list(locomotion.MPJPE_KEYPOINTS)
    rkp = {n: rng.normal(size=(4, 3)) for n in names}
    k = 1.25
    # the human is the robot scaled by k about a floor point and shifted on the floor
    hkp = {n: k * p + np.array([2.0, -1.0, 0.0]) for n, p in rkp.items()}
    local, glob = locomotion.joint_position_errors(hkp, rkp, 1.0 / k)
    assert local.shape == (4, len(names)) and local.max() < 1e-12 and glob.max() < 1e-12
    shifted = {n: p + np.array([0.0, 0.0, 0.1]) for n, p in rkp.items()}  # robot raised by 10 cm
    local, glob = locomotion.joint_position_errors(hkp, shifted, 1.0 / k)
    assert local.max() < 1e-12 and glob == pytest.approx(np.full_like(glob, 0.1))
    rot = Rotation.random(4, random_state=4).as_matrix()
    human = {"kp": {**hkp, "l_toe": hkp["l_ankle"], "r_toe": hkp["r_ankle"]}, "pelvis_rot": rot}
    q = np.zeros((4, 2))
    row = locomotion.literature_metrics(
        human,
        rkp,
        rot,
        1.0 / k,
        np.array([0.0, 0.02, 0.0, 0.0]),
        np.zeros(4),
        q,
        np.array([[-1.0, 1.0], [-1.0, 1.0]]),
        np.array([1.0, 1.0]),
        FPS,
    )
    assert row["lit_fidelity_frac"] == 1.0 and row["lit_fidelity_mean_frac"] == 1.0
    assert row["lit_mpjpe_m"] < 1e-12 and row["lit_ground_pen_frac"] == 0.25
    assert row["lit_ground_pen_depth_m"] == pytest.approx(0.02) and row["lit_jump_frames"] == 0
    assert row["lit_jl_margin_frac"] == 0.0 and row["lit_feasible_frac"] == 1.0
    assert set(row) <= set(locomotion.LITERATURE_KEYS)


def test_unexplained_jumps_need_a_slow_source():
    assert (
        locomotion.joint_region("left_knee_joint") == "l_leg"
        and locomotion.joint_region("right_wrist_roll_joint") == "r_arm"
    )
    assert (
        locomotion.joint_region("waist_pitch_joint") == "torso" and locomotion.joint_region("head_yaw_joint") == "head"
    )
    assert locomotion.joint_region("something_else") is None
    # local rotation steps: joint 1 (child of 0) turns 0.3 rad about z between frames 1 and 2
    rot = np.tile(np.eye(3), (4, 2, 1, 1))
    rot[2:, 1] = Rotation.from_rotvec([0, 0, 0.3]).as_matrix()
    rot[:, 0] = Rotation.from_rotvec([0.2, 0, 0]).as_matrix()  # the parent turning alone is no local change
    np.testing.assert_allclose(locomotion.local_rotation_steps(rot, np.array([-1, 0]), [1]), [0, 0, 0.3, 0], atol=1e-9)
    q = np.zeros((4, 2))
    q[2, 0] = 0.6  # left knee jumps into frame 2 (and back in frame 3)
    q[2:, 1] = 0.7  # left shoulder jumps into frame 2
    names = ["left_knee_joint", "left_shoulder_pitch_joint"]
    leg, arm = np.array([0, 0, 0.6, 0.6]), np.array([0, 0, 0.1, 0.1])
    un = locomotion.unexplained_jump_frames(q, names, {"l_leg": leg, "l_arm": arm})
    np.testing.assert_array_equal(un, [False, False, True, False])  # the shoulder in frame 2; the knee is explained
    np.testing.assert_array_equal(locomotion.joint_jump_frames(q), [False, False, True, True])


def test_metrics_import_without_mujoco():
    import sys

    assert "mujoco" not in sys.modules or HAS_MUJOCO
    assert callable(locomotion.evaluate_trajectory)


def test_angle_helpers_preserve_small_and_opposite_precision():
    from emr.tasks.hoi.pipeline import pose_errors

    v = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])
    np.testing.assert_array_equal(locomotion.direction_angle_deg(v, v), [0.0, 0.0])
    np.testing.assert_allclose(locomotion.direction_angle_deg(v, -v), [180.0, 180.0], atol=1e-12)
    dv = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 1e-10]])
    np.testing.assert_allclose(
        locomotion.direction_angle_deg(dv[:1], dv[1:]), [np.degrees(1e-10)], rtol=1e-6, atol=1e-15
    )

    R = Rotation.from_rotvec([[0.2, -0.5, 0.7], [0.0, 0.0, 1e-10]]).as_matrix()
    np.testing.assert_array_equal(locomotion.rotation_angle_deg(R, R), [0.0, 0.0])
    T = np.tile(np.eye(4), (2, 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = [[0.1, -0.2, 0.3], [0.0, 0.0, 0.0]]
    pos_mm, rot_deg = pose_errors(T, T)
    np.testing.assert_array_equal(pos_mm, [0.0, 0.0])
    np.testing.assert_array_equal(rot_deg, [0.0, 0.0])
    T_small = np.eye(4)[None]
    pos_mm2, rot_deg2 = pose_errors(T[1:], T_small)
    np.testing.assert_allclose(pos_mm2, [0.0], atol=1e-15)
    np.testing.assert_allclose(rot_deg2, [np.degrees(1e-10)], rtol=1e-6, atol=1e-15)
