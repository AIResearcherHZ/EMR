"""The parkour task: configs, the scene (contact episodes on terrain patches), the robot's anchors, the SQP's rows, the
whole-clip refine, and the four stages end to end on a synthetic box clip (G1, RP1) and a short real vault (when the
hhtools data is present); plus the legacy bone frames and contact label helpers that stay in the package. The V5
changes: slope feet turned at most ``max_turn_slope``, footholds on the slope bands of a curved ramp with the sole on
the surface and no foot on a wall (synthetic and the combined course), Stage 2's acceleration rows, and Stage 3's
rounds of smoothing and projection with the raised-cosine guard (smoother without deeper penetration). The V6
changes: footholds clear of the ankle housing and shin, ankle-roll-feasible soles instead of turned feet (a slope
foot kept within ``twist_max_slope`` of the runner's pelvis), C2 contact envelopes and the approach along the human's
own way, and stage 3 as one banded augmented-Lagrangian Gauss-Newton trajectory optimisation (:mod:`.traj_opt`)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr import params
from emr.datasets import parc_ms
from emr.datasets.parc_ms import ParkourClip
from emr.eval.parkour import summarize
from emr.geometry.terrain import Heightfield
from emr.human.parc import (
    PARC_JOINT_NAMES,
    PARC_SOLE_OFFSET,
    parc_limb_twist,
    parc_motion,
    parc_rest_ground,
)
from emr.tasks.parkour import ParkourResult, load_parkour_config
from emr.tasks.parkour.config import parkour_config_from_dict
from emr.tasks.parkour.contacts import clean_labels, intervals, lock_contact_targets
from emr.tasks.parkour.frames import bone_limb_frames, terrain_normals

ROBOTS = ("unitree_g1", "roboparty_rp1")


def _needs(robot: str) -> pytest.MarkDecorator:
    path = params.ROBOTS[robot].model_path
    return pytest.mark.skipif(path is None or not path.is_file(), reason=f"{robot} assets not fetched")


HAVE_DATA = parc_ms.default_parkour_dir().is_dir() and any(parc_ms.default_parkour_dir().glob("*/*.pkl"))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="hhtools parkour mocap not downloaded")


def _j(name: str) -> int:
    return PARC_JOINT_NAMES.index(name) - 1  # joint_rot has no root column


def _box(height: float = 0.3, half: float = 0.6) -> Heightfield:
    """A 3 x 3 m floor at z = 0 with a ``height`` box of half size ``half`` around the origin."""
    n = 61
    hf = np.zeros((n, n))
    xs = -1.5 + np.arange(n) * 0.05
    inside = np.abs(xs) <= half + 1e-9
    hf[np.ix_(inside, inside)] = height
    return Heightfield(hf, (-1.5, -1.5), 0.05)


def _standing_clip(t: int = 120, z: float = 0.0, terrain: Heightfield | None = None) -> ParkourClip:
    """The PARC rest pose (arms out, legs straight) with its soles at height ``z``, swaying a little."""
    root = np.zeros((t, 3))
    root[:, 0] = 0.02 * np.sin(np.linspace(0, 2 * np.pi, t))
    root[:, 2] = z - parc_rest_ground()
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (t, 1))
    motion = parc_motion(root, quat, np.tile(quat[:, None], (1, 14, 1)), 120.0)
    return ParkourClip("synthetic_box", motion, np.zeros((t, 15)), terrain, {"task": "synthetic", "frames": [0, t, 1]})


def _bent_legs(t: int = 60, twist_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Root and joint rotations of a squat (hips flexed 40 deg, knees 70 deg); ``twist_deg`` turns the thigh frames
    about the bone and the shins back (same positions, the hhtools data's twist)."""
    root = np.tile([0.0, 0.0, 0.8], (t, 1))
    root_rot = np.tile([0.0, 0.0, 0.0, 1.0], (t, 1))
    jr = np.tile([0.0, 0.0, 0.0, 1.0], (t, 14, 1))
    bend = np.linspace(0.6, 1.0, t)[:, None]
    tw = Rotation.from_rotvec(np.tile([0.0, 0.0, np.radians(twist_deg)], (t, 1)))
    for side in ("left", "right"):
        hip = Rotation.from_rotvec(bend * [0.0, -np.radians(40), 0.0])
        knee = Rotation.from_rotvec(bend * [0.0, np.radians(70), 0.0])
        jr[:, _j(f"{side}_thigh")] = (hip * tw).as_quat()
        jr[:, _j(f"{side}_shin")] = (tw.inv() * knee).as_quat()
    return root, root_rot, jr


# ----------------------------------------------------------------------------------------------- configs


@pytest.mark.parametrize("robot", ROBOTS)
def test_registered_configs_parse(robot):
    cfg = load_parkour_config("parc", robot)
    assert cfg.path == f"parkour/parc_to_{robot}.json" and cfg.human_model == "parc" and cfg.robot == robot
    assert [e.name for e in cfg.effectors] == ["left_foot", "right_foot", "left_hand", "right_hand"]
    assert [e.kind for e in cfg.effectors] == ["foot", "foot", "hand", "hand"]
    assert cfg.fps == 30.0 and cfg.terrain_scale == "leg"
    # levelled weights: contacts above the mesh above the trunk and bones above the posture
    w = cfg.weights
    assert w.contact_normal > w.mesh > w.bone > w.posture_all
    assert cfg.solver.margin > 0 and cfg.solver.substeps >= 1 and cfg.refine.enabled
    assert cfg.self_collision.capsules and cfg.effector("left_hand").surface == (
        "stub" if robot == "roboparty_rp1" else "palm"
    )
    assert load_parkour_config(params.task_config_path("parkour", "parc", robot)).path == cfg.path


def test_invalid_parkour_sections_raise():
    data = json.loads(params.task_config_path("parkour", "parc", "unitree_g1").read_text(encoding="utf-8"))
    bad = json.loads(json.dumps(data))
    bad["effectors"][0]["kind"] = "elbow"
    with pytest.raises(ValueError, match="kind"):
        parkour_config_from_dict(bad)
    order = json.loads(json.dumps(data))
    order["effectors"][1]["name"] = order["effectors"][0]["name"]
    with pytest.raises(ValueError, match="effectors"):
        parkour_config_from_dict(order)
    unknown = json.loads(json.dumps(data))
    unknown["solver"]["no_such_field"] = 1
    with pytest.raises(ValueError, match="unknown keys"):
        parkour_config_from_dict(unknown)
    for scale in ("arm", -1.0, 0):
        with pytest.raises(ValueError, match="terrain_scale"):
            parkour_config_from_dict({**data, "terrain_scale": scale})
    palm = json.loads(json.dumps(data))
    palm["effectors"][0]["surface"] = "stub"  # a foot has no stub surface
    with pytest.raises(ValueError, match="surface"):
        parkour_config_from_dict(palm)
    palm["effectors"][0].pop("surface")
    palm["effectors"][2]["surface"] = "fist"
    with pytest.raises(ValueError, match="surface"):
        parkour_config_from_dict(palm)
    assert parkour_config_from_dict({**data, "terrain_scale": "1.0"}).terrain_scale == 1.0
    assert parkour_config_from_dict({**data, "terrain_scale": "chain"}).terrain_scale == "chain"
    # the trajectory optimisation's section (V6): defaults, overrides, unknown keys
    from emr.tasks.parkour import TrajOptSpec

    cfg = parkour_config_from_dict(data)
    assert isinstance(cfg.traj_opt, TrajOptSpec) and cfg.traj_opt.enabled and cfg.traj_opt.window_size >= 300
    assert list(cfg.traj_opt.rho) == sorted(cfg.traj_opt.rho) and cfg.traj_opt.rho[0] < cfg.traj_opt.rho[-1]
    assert cfg.solver.warm_iters < cfg.solver.max_iters
    over = parkour_config_from_dict({**data, "traj_opt": {"window_size": 300, "enabled": False}})
    assert over.traj_opt.window_size == 300 and not over.traj_opt.enabled
    with pytest.raises(ValueError, match="unknown keys"):
        parkour_config_from_dict({**data, "traj_opt": {"no_such_field": 1}})


# ------------------------------------------------------------------------------------- scene and anchors

G1_LENGTHS = {"leg": 0.6237, "arm": 0.3688}


def _dims(sole=(0.2, 0.08), roll=0.26):
    """Robot dimensions with a rectangular sole (heel 5 cm behind the ankle) and a 10 x 6 cm palm."""
    from emr.tasks.parkour.anchors import EffectorDims, RobotDims

    def face(length, width, back, h, normal, fwd, left):
        n, f, lt = (np.asarray(v, dtype=float) for v in (normal, fwd, left))
        c0 = n * h
        cor = [c0 + f * a + lt * b for a in (-back, length - back) for b in (0.5 * width, -0.5 * width)]
        return EffectorDims("x", 0, np.array(cor), c0 + f * (0.5 * length - back), n, f, lt, h, length, width)

    foot = face(sole[0], sole[1], 0.05, 0.04, (0, 0, -1), (1, 0, 0), (0, 1, 0))
    hand = face(0.10, 0.06, 0.0, 0.02, (0, -1, 0), (1, 0, 0), (0, 0, 1))
    return RobotDims(
        (foot, foot, hand, hand), 0.62, 0.37, np.array([[0, 0.1, 0], [0, -0.1, 0]]),
        np.array([[0, 0.15, 0.4], [0, -0.15, 0.4]]), 0.1, (-0.87, 0.52), (-roll, roll),
    )  # fmt: skip


def test_scene_finds_the_feet_on_the_box_top_and_scales_the_terrain():
    from emr.tasks.parkour.scene import build_scene, human_limb_lengths, resolve_terrain_scale

    clip = _standing_clip(120, 0.3 - 0.04, _box()).resample(30.0)  # soles 4 cm inside the box: the data's misfit
    cfg = load_parkour_config("parc", "unitree_g1")
    sc = build_scene(clip, cfg, G1_LENGTHS)
    human = human_limb_lengths(clip.motion)
    assert sc.sigma == pytest.approx(G1_LENGTHS["leg"] / human["leg"]) and sc.terrain_scale == sc.sigma
    assert sc.terrain.hf.max() == pytest.approx(0.3 * sc.sigma)  # the terrain is scaled with the motion
    assert sc.labels[:, :2].all() and not sc.labels[:, 2:].any()  # feet on the box, hands free
    assert len(sc.episodes) == 2 and not sc.flight.any()
    for ep in sc.episodes:
        patch = sc.seg.patches[ep.patch_id]
        assert patch.kind == "support" and ep.normal[2] > 0.999
        assert abs(patch.signed_distance(ep.point)) < 1e-9  # cleaned onto the patch plane
        assert ep.depth > 0.02  # the ankle is closer to the top than its height above the sole: the misfit
    assert resolve_terrain_scale("chain", human, G1_LENGTHS) == pytest.approx(
        0.5 * (G1_LENGTHS["leg"] / human["leg"] + G1_LENGTHS["arm"] / human["arm"])
    )
    assert resolve_terrain_scale(1.0, human, G1_LENGTHS) == 1.0
    true_size = build_scene(clip, parkour_config_from_dict({**_raw("unitree_g1"), "terrain_scale": 1.0}), G1_LENGTHS)
    assert true_size.terrain.hf.max() == pytest.approx(0.3) and true_size.sigma == pytest.approx(sc.sigma)


def _raw(robot):
    return json.loads(params.task_config_path("parkour", "parc", robot).read_text(encoding="utf-8"))


def _beam(width_cells=5, height=0.4):
    """A beam along x, ``width_cells`` cells of 5 cm wide, on a 4 x 3 m floor."""
    hf = np.zeros((81, 61))
    mid = 30
    hf[10:71, mid - width_cells // 2 : mid + width_cells // 2 + 1] = height
    return Heightfield(hf, (-2.0, -1.5), 0.05)


def test_anchor_footprint_is_moved_into_its_patch_and_turned_along_a_beam():
    from emr.geometry.terrain import segment_terrain
    from emr.tasks.parkour.anchors import contact_targets, plan_anchors
    from emr.tasks.parkour.config import AnchorSpec
    from emr.tasks.parkour.scene import ContactEpisode, ParkourScene

    terrain = _beam()
    seg = segment_terrain(terrain)
    top = next(p for p in seg.patches if p.kind in ("beam", "support"))
    n = np.asarray(top.normal)
    t_len = 30
    human = np.zeros((t_len, 15, 3))
    names = list(PARC_JOINT_NAMES)
    human[:, names.index("left_shin")] = [0.0, 0.11, 0.9]  # the shin stands on the ankle
    human[:, names.index("left_foot")] = [0.0, 0.11, 0.45]
    human[:6, names.index("left_foot"), 2] += np.linspace(0.12, 0.02, 6)  # coming down onto the beam
    human[:, names.index("right_shin")] = [0.3, -0.02, 0.9]
    human[:, names.index("right_foot")] = [0.3, -0.02, 0.45]
    # the left foot near the rim of the beam, heading 30 deg off its axis; the right foot at its middle
    heading = np.array([np.cos(np.radians(30)), np.sin(np.radians(30)), 0.0])
    eps = [
        ContactEpisode(0, 6, 30, top.patch_id, top.project(np.array([0.0, 0.11, 0.4])), n, heading),
        ContactEpisode(1, 0, 30, top.patch_id, top.project(np.array([0.3, -0.02, 0.4])), n, np.array([1.0, 0, 0])),
    ]
    scene = ParkourScene(
        30.0, 0.75, 0.75, terrain, seg, human, {k: i for i, k in enumerate(names)}, 0.1,
        np.ones((t_len, 4), dtype=bool), eps, np.zeros((t_len, 4, 3)), np.zeros(t_len, dtype=bool),
    )  # fmt: skip
    dims = _dims()
    anchors = plan_anchors(scene, dims, AnchorSpec())
    for an in anchors:
        off = dims.effectors[an.effector].plane_offsets()
        pts = an.point[None] + off[:, :1] * an.heading + off[:, 1:] * np.cross(an.normal, an.heading)
        assert an.fits and top.contains(pts, -0.004).all()  # the whole sole lies on the beam
        assert abs(an.normal @ an.heading) < 1e-9 and np.linalg.norm(an.heading) == pytest.approx(1.0)
    left, right = anchors
    assert left.moved > 0.02 and abs(left.heading[1]) < abs(heading[1])  # moved in and turned towards the beam
    assert right.moved < 0.02 and right.turned == 0.0
    tg = contact_targets(anchors, t_len, ramp=6)
    assert tg["on"][6:, 0].all() and not tg["on"][:6, 0].any()
    act = tg["act"][:7, 0]
    assert act[0] > 0 and (np.diff(act) > 0).all() and act[6] == 1.0  # ramped in over the approach
    # coming down onto the anchor the human's own way (V6: its ankle's height above where it lands)
    assert tg["height"][0, 0] > tg["height"][5, 0] > 0 and tg["height"][6, 0] == 0.0
    assert np.allclose(tg["height"][:6, 0], np.linspace(0.12, 0.02, 6))
    assert np.allclose(tg["point"][6:, 0], left.point) and (tg["index"][:, 1] == 1).all()


def _beam_scene(feet, t_len=30, width_cells=3):
    """Two feet held all clip on a beam along x (``feet``: per foot its (x, y) on the top), headed along it."""
    from emr.geometry.terrain import segment_terrain
    from emr.tasks.parkour.scene import ContactEpisode, ParkourScene

    terrain = _beam(width_cells)
    seg = segment_terrain(terrain)
    top = next(p for p in seg.patches if p.kind in ("beam", "support"))
    n = np.asarray(top.normal)
    names = list(PARC_JOINT_NAMES)
    human = np.zeros((t_len, 15, 3))
    eps = []
    for e, (side, (x, y)) in enumerate(zip(("left", "right"), feet, strict=True)):
        human[:, names.index(f"{side}_shin")] = [x, y, 0.9]
        human[:, names.index(f"{side}_foot")] = [x, y, 0.45]
        eps.append(
            ContactEpisode(e, 0, t_len, top.patch_id, top.project(np.array([x, y, 0.4])), n, np.array([1.0, 0, 0]))
        )
    scene = ParkourScene(
        30.0, 0.75, 0.75, terrain, seg, human, {k: i for i, k in enumerate(names)}, 0.1,
        np.ones((t_len, 4), dtype=bool), eps, np.zeros((t_len, 4, 3)), np.zeros(t_len, dtype=bool),
    )  # fmt: skip
    return scene, top


def test_two_feet_side_by_side_on_a_narrow_beam_keep_their_place_along_it():
    from emr.tasks.parkour.anchors import plan_anchors
    from emr.tasks.parkour.config import AnchorSpec

    # a 20 cm beam and two 12 cm soles that need 18 cm between their centres: they do not fit side by side
    scene, top = _beam_scene([(0.02, 0.09), (-0.01, -0.09)], width_cells=5)
    dims = _dims(sole=(0.2, 0.12))
    left, right = plan_anchors(scene, dims, AnchorSpec())
    for an, x in ((left, 0.02), (right, -0.01)):
        assert abs(an.point[0] - x) < 0.01  # where the human's foot is along the beam, not in front of the other
        assert top.contains(an.point[None], 0.0).all() and not an.fits  # on the beam, its outer edge over the side
    gap = left.point[1] - right.point[1]
    assert 0.12 + 0.03 - 1e-9 <= gap <= 0.12 + 0.06 + 1e-9  # the soles apart, by at least half the wanted gap
    # on a beam wide enough for both, the soles lie on it whole
    scene, top = _beam_scene([(0.02, 0.09), (-0.01, -0.09)], width_cells=9)
    for an in plan_anchors(scene, dims, AnchorSpec()):
        off = dims.effectors[an.effector].plane_offsets()
        pts = an.point[None] + off[:, :1] * an.heading + off[:, 1:] * np.cross(an.normal, an.heading)
        assert an.fits and top.contains(pts, -0.004).all()
    # on one too narrow even for their middles, one foot goes behind the other
    scene, top = _beam_scene([(0.02, 0.09), (-0.01, -0.09)], width_cells=3)
    left, right = plan_anchors(scene, _dims(), AnchorSpec())
    assert abs(left.point[1] - right.point[1]) < 0.01 and abs(left.point[0] - right.point[0]) > 0.2


def test_a_foot_the_body_hangs_from_is_weakened():
    from emr.tasks.parkour.anchors import RobotAnchor, contact_targets, hanging_feet
    from emr.tasks.parkour.config import AnchorSpec

    dims, t_len = _dims(), 20
    up, fwd = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    tg = contact_targets([RobotAnchor(0, 0, t_len, 0, np.array([0.0, 0.1, 1.0]), up, fwd)], t_len)
    root = np.tile([0.0, 0.0, 1.6], (t_len, 1))
    root[10:, 2] = 0.9  # the hip sinks below the foot's plane: the foot is hooked on a wall top
    hanging_feet(tg, root, np.tile(np.eye(3), (t_len, 1, 1)), dims, AnchorSpec())
    assert (tg["flat"][:10, 0] == 1.0).all() and (tg["scale"][:10, 0] == 1.0).all()
    assert (tg["flat"][10:, 0] == 0.0).all() and (tg["scale"][10:, 0] == AnchorSpec().hang_scale).all()
    assert (tg["flat"][:, 1:] == 1.0).all()


@_needs("roboparty_rp1")
def test_a_stub_hand_bears_on_its_side_or_its_end(engines):
    from emr.eval.parkour import robot_surface
    from emr.tasks.parkour.anchors import plan_anchors
    from emr.tasks.parkour.scene import ContactEpisode

    eng = engines("roboparty_rp1")
    surf = robot_surface("roboparty_rp1")
    for e, name in ((2, "left"), (3, "right")):
        side, end = eng.dims.faces[e]
        assert eng.dims.effectors[e] is side and abs(side.normal @ end.normal) < 1e-9
        assert side.normal[1] * (-1 if name == "left" else 1) > 0.99  # towards the body's mid-plane
        assert end.normal[0] > 0.99 and end.height > side.height  # the far end of the link, past the wrist
        # the evaluation counts the same two faces
        geo = surf.effector(f"{name}_hand", "stub", side.link)
        assert geo.normals.shape == (2, 3)
        assert (
            np.degrees(np.arccos(np.clip(np.sum(geo.normals * [side.normal, end.normal], axis=-1), -1, 1))).max() < 3.0
        )
    assert len(eng.dims.faces[0]) == 1 and len(engines("unitree_g1").dims.faces[2]) == 1  # feet and palms: one face
    # the face follows the forearm: standing on the surface -> the end, lying along it -> the side
    scene, top = _beam_scene([(0.0, 0.03), (0.3, -0.03)], width_cells=9)
    names = list(PARC_JOINT_NAMES)
    n = np.asarray(top.normal)
    scene.human[:, names.index("left_hand")] = [0.6, 0.1, 0.45]
    scene.human[:, names.index("left_lower_arm")] = [0.6, 0.1, 0.75]  # the forearm stands on the top
    scene.human[:, names.index("right_hand")] = [0.6, -0.1, 0.45]
    scene.human[:, names.index("right_lower_arm")] = [0.35, -0.1, 0.5]  # the forearm lies along it
    scene.episodes += [
        ContactEpisode(2, 0, 30, top.patch_id, top.project(np.array([0.6, 0.1, 0.4])), n, np.array([1.0, 0, 0])),
        ContactEpisode(3, 0, 30, top.patch_id, top.project(np.array([0.6, -0.1, 0.4])), n, np.array([1.0, 0, 0])),
    ]
    anchors = plan_anchors(scene, eng.dims, eng.config.anchors)
    assert [a.face for a in anchors] == [0, 0, 1, 0] and anchors[2].to_dict()["face"] == 1


def _slope_scene(slope_deg: float, foot_dir: np.ndarray, pelvis_dir: np.ndarray | None = None):
    """A plane rising along y at ``slope_deg``, a vertical left leg standing on it with the foot along ``foot_dir``
    and (optionally) the runner's pelvis facing ``pelvis_dir``: the scene, its slope patch and the leg's direction."""
    from emr.geometry.terrain import segment_terrain
    from emr.tasks.parkour.scene import ContactEpisode, ParkourScene

    n_cells = 61
    ys = np.arange(n_cells) * 0.05
    terrain = Heightfield(np.tile(np.tan(np.radians(slope_deg)) * ys, (n_cells, 1)), (0.0, 0.0), 0.05)
    seg = segment_terrain(terrain)
    slope = max(seg.patches, key=lambda p: p.area)
    n = np.asarray(slope.normal)
    names = list(PARC_JOINT_NAMES)
    foot = slope.project(np.array([1.5, 1.5, 1.5 * np.tan(np.radians(slope_deg)) + 0.05]))
    human = np.zeros((20, 15, 3))
    ankle = foot + 0.08 * n
    human[:, names.index("left_foot")] = ankle
    human[:, names.index("left_shin")] = ankle + [0.0, 0.0, 0.4]  # a vertical leg (ankle to hip)
    human[:, names.index("left_thigh")] = ankle + [0.0, 0.0, 0.8]
    if pelvis_dir is not None:  # the pelvis frame of the hips and the spine: forward = left x up
        up, fwd = np.array([0.0, 0.0, 1.0]), _unit(pelvis_dir)
        left = np.cross(up, fwd)
        human[:, names.index("pelvis")] = ankle + [0.0, 0.0, 0.85]
        human[:, names.index("torso")] = ankle + [0.0, 0.0, 1.1]
        human[:, names.index("left_thigh")] = ankle + [0.0, 0.0, 0.8] + 0.1 * left
        human[:, names.index("right_thigh")] = ankle + [0.0, 0.0, 0.8] - 0.1 * left
    ep = ContactEpisode(0, 0, 20, slope.patch_id, foot, n, _unit(foot_dir - (foot_dir @ n) * n))
    scene = ParkourScene(
        30.0, 0.75, 0.75, terrain, seg, human, {k: i for i, k in enumerate(names)}, 0.1,
        np.ones((20, 4), dtype=bool), [ep], np.zeros((20, 4, 3)), np.zeros(20, dtype=bool),
    )  # fmt: skip
    return scene, slope, np.array([0.0, 0.0, 1.0])


def test_steep_sideways_slope_tilts_the_sole_instead_of_turning_the_foot():
    """A vertical leg on a 35 deg slope, the foot along the contour: the whole 35 deg lean is across the foot, more
    than a 15 deg ankle roll takes. V4 turned the foot 75 deg towards the fall line, V5 25 deg (a twisted hip on the
    clips' slopes); V6 keeps the heading and tilts the planned sole towards the leg by what the lean exceeds the
    roll range plus ``roll_leg_slack`` (an edge of the sole bears, the other is lifted): the sole normal, the corner
    heights and the tilt follow :func:`~.anchors.feasible_sole`. An ankle that rolls 40 deg lays the sole flat."""
    from emr.tasks.parkour.anchors import feasible_sole, leg_roll, plan_anchors
    from emr.tasks.parkour.config import AnchorSpec

    scene, slope, up = _slope_scene(35.0, np.array([1.0, 0.0, 0.0]))
    assert slope.kind == "slope"
    spec = AnchorSpec()
    (an,) = plan_anchors(scene, _dims(roll=np.radians(15.0)), spec)
    assert scene.seg.patches[an.patch_id].kind == "slope" and an.fits and an.turned == 0.0
    roll = leg_roll(up, an.normal, an.heading)
    assert abs(roll) == pytest.approx(np.radians(35.0), abs=1e-3)
    excess = np.degrees(abs(roll)) - 15.0 - spec.roll_leg_slack
    assert an.sole_tilt == pytest.approx(excess, abs=1e-6) and 0.0 < an.sole_tilt <= spec.sole_tilt_max
    # the sole normal is turned from the patch normal towards the leg by the tilt, about the foot's forward axis
    assert np.degrees(np.arccos(an.sole_normal @ an.normal)) == pytest.approx(an.sole_tilt, abs=1e-6)
    assert an.sole_normal @ up > an.normal @ up and abs(an.sole_normal @ an.heading) < 1e-9
    # one edge bears (height 0), the other is lifted by the sole's width times the tilt's sine
    h = an.corner_height
    width = 0.08
    assert h.min() == 0.0 and h.max() == pytest.approx(width * np.sin(np.radians(an.sole_tilt)), abs=1e-9)
    off = _dims().effectors[0].plane_offsets()[:4]
    n2, h2, t2 = feasible_sole(up, an.normal, an.heading, off, np.radians(22.0), np.radians(25.0))
    assert np.allclose(n2, an.sole_normal) and np.allclose(h2, h) and np.degrees(t2) == pytest.approx(an.sole_tilt)
    # the tilt is capped at sole_tilt_max
    (capped,) = plan_anchors(scene, _dims(roll=np.radians(15.0)), AnchorSpec(sole_tilt_max=5.0))
    assert capped.sole_tilt == pytest.approx(5.0)
    (flat,) = plan_anchors(scene, _dims(roll=np.radians(40.0)), spec)
    assert flat.turned == 0.0 and flat.sole_tilt == 0.0 and np.allclose(flat.sole_normal, flat.normal)
    assert np.allclose(flat.corner_height, 0.0)


def test_slope_foot_is_kept_within_the_twist_limit_of_the_runners_pelvis():
    """On a gentle (12 deg) slope, where the ankle rolls the sole flat at any heading, a human foot turned 40 deg
    from the runner's pelvis is turned back to ``twist_max_slope`` (20 deg) of it, within ``max_turn_slope``; one
    turned 10 deg keeps its heading. Without the pelvis (no hips in the scene) the heading is the human's."""
    from emr.tasks.parkour.anchors import _signed_turn, plan_anchors
    from emr.tasks.parkour.config import AnchorSpec

    spec = AnchorSpec()
    pelvis = np.array([1.0, 0.0, 0.0])
    for twist, want in ((40.0, spec.twist_max_slope), (10.0, 10.0)):
        foot_dir = np.array([np.cos(np.radians(twist)), np.sin(np.radians(twist)), 0.0])
        scene, slope, _ = _slope_scene(12.0, foot_dir, pelvis)
        assert slope.kind == "slope"
        (an,) = plan_anchors(scene, _dims(roll=np.radians(15.0)), spec)
        got = _signed_turn(pelvis, an.heading, an.normal)
        assert abs(got) == pytest.approx(want, abs=1.0) and abs(an.turned) <= spec.max_turn_slope
        assert an.sole_tilt == 0.0
    scene, _, _ = _slope_scene(12.0, np.array([np.cos(np.radians(40.0)), np.sin(np.radians(40.0)), 0.0]))
    (free,) = plan_anchors(scene, _dims(roll=np.radians(15.0)), spec)
    assert free.turned == 0.0


def test_foothold_keeps_the_ankle_housing_and_shin_clear_of_a_riser():
    """A foot planted with its heel 6 cm from the riser of a 30 cm step and the leg leaning over the step (stepping
    up): the lower shin comes within ``shin_clear`` of the step's face, so the anchor is moved back along the floor
    until it clears it; with the clearance off (``clear_cost`` 0) the foot stays where the human's is."""
    from emr.geometry.terrain import segment_terrain
    from emr.tasks.parkour.anchors import ankle_gap, plan_anchors
    from emr.tasks.parkour.config import AnchorSpec
    from emr.tasks.parkour.scene import ContactEpisode, ParkourScene

    n_cells = 61
    xs = np.arange(n_cells) * 0.05
    hf = np.where(xs[:, None] >= 1.6, 0.3, 0.0) * np.ones((1, n_cells))  # a step rising at x = 1.6
    terrain = Heightfield(hf, (0.0, 0.0), 0.05)
    seg = segment_terrain(terrain)
    floor = next(p for p in seg.patches if p.kind != "wall" and abs(p.normal[2] - 1.0) < 1e-6 and p.contains(
        np.array([[1.0, 1.5, 0.0]]), 0.0).all())  # fmt: skip
    names = list(PARC_JOINT_NAMES)
    point = np.array([1.49, 1.5, 0.0])  # the ankle; the foot points away from the step, its heel 5 cm behind
    human = np.zeros((20, 15, 3))
    ankle = point + [0.0, 0.0, 0.08]
    lean = np.array([0.8, 0.0, 0.6])  # the leg leans over the step
    human[:, names.index("left_foot")] = ankle
    human[:, names.index("left_shin")] = ankle + 0.4 * lean
    human[:, names.index("left_thigh")] = ankle + 0.8 * lean
    ep = ContactEpisode(0, 0, 20, floor.patch_id, point, np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0]))
    scene = ParkourScene(
        30.0, 0.75, 0.75, terrain, seg, human, {k: i for i, k in enumerate(names)}, 0.1,
        np.ones((20, 4), dtype=bool), [ep], np.zeros((20, 4, 3)), np.zeros(20, dtype=bool),
    )  # fmt: skip
    dims = _dims(sole=(0.2, 0.08))
    spec = AnchorSpec()
    up = lean
    gap0 = ankle_gap(terrain, point[None], np.array([0.0, 0.0, 1.0]), up, dims.effectors[0], spec)[0]
    assert gap0 > 0.0  # where the human stands, the shin is too close to the step
    (an,) = plan_anchors(scene, dims, spec)
    assert an.ankle_gap == 0.0 and an.point[0] < point[0] - 0.005 and an.fits
    assert ankle_gap(terrain, an.point[None], an.normal, up, dims.effectors[0], spec)[0] == 0.0
    (off,) = plan_anchors(scene, dims, AnchorSpec(clear_cost=0.0))
    assert off.moved < 0.005 and off.ankle_gap > 0.0


def test_contact_envelopes_rise_and_fall_along_c2_curves():
    """The envelopes of :func:`~.anchors.contact_targets` for a foot planted at frame 20 until frame 50 (ramp 10,
    release 5): ``env_n`` rises from 0 to 1 over the 10 frames before the contact along the smootherstep (C2: its
    first and second differences start and end near 0), is 1 through the whole contact and falls over the 5 frames
    after it; ``env_t`` is its square in the approach (the anchor's pull comes late); ``slip_w`` is 1 between two
    frames of the contact and 0 out of it; no weight jumps by more than a few tenths between frames. The human
    ankle's way comes in shifted onto the anchor (the target starts on the human's way and ends on the anchor) and
    goes out from it; a contact that follows soon shortens the release to half the gap."""
    from emr.tasks.parkour.anchors import RobotAnchor, contact_targets, smootherstep

    x = np.linspace(0.0, 1.0, 101)
    s5 = smootherstep(x)
    assert s5[0] == 0.0 and s5[-1] == 1.0 and (np.diff(s5) >= 0).all()
    h = 1e-3  # first and second differences at both ends: 0 to O(h)
    for x0, sgn in ((0.0, 1.0), (1.0, -1.0)):
        f0, f1, f2 = smootherstep(np.array([x0, x0 + sgn * h, x0 + 2 * sgn * h]))
        assert abs(f1 - f0) / h < 1e-4 and abs(f2 - 2 * f1 + f0) / h**2 < 0.1
    t_len = 60
    up, fwd = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    an = RobotAnchor(0, 20, 50, 0, np.array([0.5, 0.1, 0.0]), up, fwd)
    an.approach = np.stack([np.linspace(-0.5, -0.05, 12), np.zeros(12), np.zeros(12)], -1)
    an.approach_height = np.linspace(0.2, 0.01, 12)
    an.clearance = np.zeros(12)
    an.shift = np.array([0.03, 0.0, 0.0])
    an.depart = np.stack([np.linspace(0.05, 0.6, 12), np.zeros(12), np.zeros(12)], -1)
    an.depart_height = np.linspace(0.01, 0.2, 12)
    tg = contact_targets([an], t_len, ramp=10, release=5)
    env_n, env_t, slip = tg["env_n"][:, 0], tg["env_t"][:, 0], tg["slip_w"][:, 0]
    assert (env_n[:10] == 0.0).all() and (env_n[20:50] == 1.0).all() and (env_n[55:] == 0.0).all()
    assert (np.diff(env_n[9:21]) > 0).all() and env_n[19] < 1.0 and env_n[10] < 0.01
    assert (np.diff(env_n[49:56]) < 0).all() and 0.0 < env_n[54] < 0.2 and env_n[50] > 0.9
    assert np.allclose(env_t[10:20], env_n[10:20] ** 2) and (env_t[20:55] == env_n[20:55]).all()
    assert np.abs(np.diff(env_n)).max() < 0.35 and np.abs(np.diff(np.diff(env_n[5:25]))).max() < 0.2
    assert (slip[:20] == 0.0).all() and (slip[49:] == 0.0).all() and (slip[20:49] == 1.0).all()
    assert tg["on"][20:50, 0].all() and not tg["on"][50:, 0].any() and (tg["index"][10:55, 0] == 0).all()
    # the target: the human's way, shifted onto the anchor as the envelope rises; its height the human's own
    pt = tg["point"][10:20, 0]
    rise = env_n[10:20]
    assert np.allclose(pt, an.point + an.approach[-10:] - (1.0 - rise)[:, None] * an.shift)
    assert np.allclose(tg["height"][10:20, 0], an.approach_height[-10:]) and (tg["height"][20:50, 0] == 0.0).all()
    assert np.allclose(tg["point"][50:55, 0], an.point + an.depart[:5])
    assert np.allclose(tg["height"][50:55, 0], an.depart_height[:5])
    assert np.allclose(tg["sole_normal"][10:55, 0], up) and np.allclose(tg["corner_height"][20:50, 0], 0.0)
    # a second contact 6 frames later: the release takes half the gap, the next approach the rest
    nxt = RobotAnchor(0, 56, 60, 0, np.array([1.0, 0.1, 0.0]), up, fwd)
    tg2 = contact_targets([an, nxt], t_len, ramp=10, release=5)
    assert (tg2["index"][50:53, 0] == 0).all() and (tg2["index"][53:, 0] == 1).all()
    assert tg2["env_n"][52, 0] > 0.0 and tg2["env_n"][53, 0] < tg2["env_n"][55, 0] < 1.0


def test_block_banded_solve_matches_a_dense_solve():
    """The block Cholesky of :func:`~.traj_opt.block_banded_solve` on a random positive definite system coupling each
    frame with the three before it (the acceleration, jerk and swept rows' band), against a dense solve; NaN for an
    indefinite one."""
    from emr.tasks.parkour.traj_opt import block_banded_solve

    rng = np.random.default_rng(3)
    t_len, n = 23, 5
    dense = np.eye(t_len * n) * 2.0
    for t in range(3, t_len):
        m = rng.normal(size=(n, 4 * n)) * 0.5
        dense[(t - 3) * n : (t + 1) * n, (t - 3) * n : (t + 1) * n] += m.T @ m
    hb = np.zeros((4, t_len, n, n))
    for d in range(4):
        for t in range(d, t_len):
            hb[d, t] = dense[t * n : (t + 1) * n, (t - d) * n : (t - d + 1) * n]
    b = rng.normal(size=(t_len, n))
    x = block_banded_solve(hb, b)
    assert np.allclose(x.reshape(-1), np.linalg.solve(dense, b.reshape(-1)), atol=1e-10)
    hb[0, 5] -= 50.0 * np.eye(n)
    assert np.isnan(block_banded_solve(hb, b)).all()


def _quarter_pipe(radius: float = 1.2, top_deg: float = 80.0) -> Heightfield:
    """A quarter pipe rising along y from y = -1 (a circle of ``radius`` up to ``top_deg``), then a level top, on a
    2 x 5 m grid of 5 cm cells: the curved ramps of the hhtools courses, whose upper part is steeper than 50 deg."""
    xs = -1.0 + np.arange(41) * 0.05
    ys = -2.5 + np.arange(101) * 0.05
    s = np.clip(ys + 1.0, 0.0, radius * np.sin(np.radians(top_deg)))
    return Heightfield(np.tile(radius - np.sqrt(radius**2 - s**2), (len(xs), 1)), (xs[0], ys[0]), 0.05)


def _unit(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, dtype=np.float64) / np.linalg.norm(v)


def test_feet_on_a_curved_ramp_are_anchored_on_its_slope_bands_with_the_sole_on_the_surface():
    """V4 took the upper part of a curved ramp (60 - 72 deg) for a wall and set the sole upright against it. V5 cuts
    the ramp into planar slope bands up to the wall limit (72.5 deg): the scene puts a foot pressed on the 60 deg
    part on such a band, and the planner sets the sole on the surface under it without a turn, every corner within
    the planar tolerance of the surface (the sole spans two bands); where that surface is smooth under the sole (the
    40 deg foot) on its least-squares plane, the true normal there, not the band's own plane. The foothold
    metrics of the anchors count two slope feet and no wall foot; the part past the wall limit stays a wall (the
    scene's rejection of a foot there that does not push into it or that dangles: ``test_parkour_terrain.py``; on
    a real course: :func:`test_no_foot_is_anchored_on_a_wall_on_the_combined_course`)."""
    from emr.eval.parkour import WALL_FOOT_NZ, foothold_metrics
    from emr.geometry.terrain import PLANAR_OFFSET, STEEP_DEG, WALL_NZ, segment_terrain
    from emr.tasks.parkour.anchors import plan_anchors
    from emr.tasks.parkour.config import AnchorSpec, SceneSpec
    from emr.tasks.parkour.scene import ParkourScene, _episode

    terrain, radius, t_len = _quarter_pipe(), 1.2, 12
    seg = segment_terrain(terrain)
    bands = [p for p in seg.patches if p.kind == "slope"]
    assert len(bands) >= 4 and all(p.normal[2] >= WALL_NZ for p in bands)
    assert any(STEEP_DEG < p.tilt_deg < 72.5 for p in bands)  # steeper than a support, still a slope
    names = list(PARC_JOINT_NAMES)
    human = np.zeros((t_len, 15, 3))
    eps, surf_n = [], []
    for e, (side, deg, x) in enumerate((("left", 60.0, -0.25), ("right", 40.0, 0.25))):
        a = np.radians(deg)
        n = np.array([0.0, -np.sin(a), np.cos(a)])  # the surface normal there
        on = np.array([x, -1.0 + radius * np.sin(a), radius - radius * np.cos(a)])
        ankle = on + 0.08 * n
        leg = _unit(n + [0.0, 0.0, 0.6])  # the leg leans out of the ramp, in the fall line's plane
        human[:, names.index(f"{side}_foot")] = ankle
        human[:, names.index(f"{side}_shin")] = ankle + 0.4 * leg
        human[:, names.index(f"{side}_thigh")] = ankle + 0.8 * leg
        cp, up = np.tile(ankle, (t_len, 1)), np.tile(leg, (t_len, 1))
        hinge = np.tile(_unit(np.cross(leg, [0.0, 0.0, 1.0])), (t_len, 1))
        ep = _episode(e, 0, t_len, cp, up, hinge, seg, 1.0, 0.09, SceneSpec())
        assert ep is not None and seg.patches[ep.patch_id].kind == "slope"
        eps.append(ep)
        surf_n.append(n)
    assert STEEP_DEG < seg.patches[eps[0].patch_id].tilt_deg < 72.5  # the left foot is on a steep band
    scene = ParkourScene(
        30.0, 1.0, 1.0, terrain, seg, human, {k: i for i, k in enumerate(names)}, 0.1,
        np.ones((t_len, 4), dtype=bool), eps, np.zeros((t_len, 4, 3)), np.zeros(t_len, dtype=bool),
    )  # fmt: skip
    dims = _dims()
    anchors = plan_anchors(scene, dims, AnchorSpec())
    assert len(anchors) == 2

    def deg(a, b):
        return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))

    for an, n in zip(anchors, surf_n, strict=True):
        band = seg.patches[an.patch_id]
        assert band.kind == "slope" and an.fits and an.turned == 0.0 and an.mode == "flat"
        assert an.normal[2] >= WALL_FOOT_NZ and deg(an.normal, n) < 4.0  # V4's upright sole was 60 deg off
        assert an.heading[1] > 0.4 and an.heading[2] > 0.0  # up the fall line
        # the sole's corners and centre on the true surface: within the planar tolerance of it along its normal
        off = dims.effectors[0].plane_offsets()
        pts = an.point + off[:, :1] * an.heading + off[:, 1:] * np.cross(an.normal, an.heading)
        assert np.abs((pts[:, 2] - terrain.height(pts[:, :2])) * an.normal[2]).max() <= PLANAR_OFFSET
    gentle = anchors[1]  # the sole on the surface's own plane, turned from its band's fitted plane
    assert deg(gentle.normal, seg.patches[gentle.patch_id].normal) > 3.0 and deg(gentle.normal, surf_n[1]) < 1.0
    m = foothold_metrics([a.to_dict() for a in anchors], seg)
    assert m["foot_anchors"] == 2 and m["slope_foot_anchors"] == 2 and m["wall_foot_anchors"] == 0
    assert m["slope_foot_turn_max_deg"] == 0.0 and m["foothold_worst"]["wall"] == []
    # past the wall limit (the top 7.5 deg of the pipe) it is a wall, which the metrics would count
    (wall,) = [p for p in seg.patches if p.kind == "wall"]
    assert wall.normal[2] < WALL_FOOT_NZ


def test_root_shift_brings_the_hip_within_reach_and_is_smooth():
    from emr.geometry.terrain import segment_terrain
    from emr.tasks.parkour.anchors import RobotAnchor, plan_root
    from emr.tasks.parkour.config import AnchorSpec
    from emr.tasks.parkour.scene import ParkourScene

    terrain = Heightfield(np.zeros((41, 41)), (-1.0, -1.0), 0.05)
    seg = segment_terrain(terrain)
    t_len = 60
    scene = ParkourScene(
        30.0, 0.75, 0.75, terrain, seg, np.zeros((t_len, 15, 3)), {}, 0.1, np.zeros((t_len, 4), dtype=bool), [],
        np.zeros((t_len, 4, 3)), np.zeros(t_len, dtype=bool),
    )  # fmt: skip
    dims = _dims()
    up = np.array([0.0, 0.0, 1.0])
    an = RobotAnchor(0, 20, 40, 0, np.array([0.0, 0.1, 0.0]), up, np.array([1.0, 0.0, 0.0]))
    pelvis = np.tile([0.0, 0.0, 0.75], (t_len, 1))  # 9 cm higher than the leg reaches
    eye = np.tile(np.eye(3), (t_len, 1, 1))
    spec = AnchorSpec()
    plan = plan_root(scene, [an], dims, pelvis, eye, eye, spec)
    hip = pelvis + plan.root_shift + dims.hips[0]
    dist = np.linalg.norm(an.point + up * dims.effectors[0].height - hip, axis=-1)
    assert dist[20:40].max() < spec.reach * dims.leg + 0.01 and not an.relaxed
    assert np.linalg.norm(plan.root_shift[0]) < 0.05  # fades away from the contact
    assert np.abs(np.diff(plan.root_shift, 2, axis=0)).max() < 0.004  # no step in the shift
    far = RobotAnchor(0, 20, 40, 0, np.array([1.5, 0.1, 0.0]), up, np.array([1.0, 0.0, 0.0]))
    assert plan_root(scene, [far], dims, pelvis, eye, eye, spec).anchors[0].relaxed  # out of reach: flagged


def test_sliding_hand_contact_is_cut_into_spans():
    from emr.tasks.parkour.scene import split_slides

    still = np.zeros((20, 3))
    assert split_slides(still, 0.06, 4, offset=10) == [(10, 30)]
    slide = np.zeros((30, 3))
    slide[:, 0] = np.concatenate([np.zeros(10), np.linspace(0.0, 0.3, 10), np.full(10, 0.3)])  # rest, slide, rest
    spans = split_slides(slide, 0.06, 4)
    assert spans[0][0] == 0 and spans[-1][1] == 30 and len(spans) >= 2
    for a, b in spans:
        assert np.linalg.norm(slide[a:b] - slide[a:b].mean(axis=0), axis=-1).max() <= 0.06 + 1e-9
    assert split_slides(np.linspace(0, 1, 12)[:, None] * np.ones(3), 0.01, 4) == []  # all on the way


# ------------------------------------------------------------------------------------------ rows, refine


def test_rotation_helpers_match_scipy():
    pytest.importorskip("jax")
    from emr.solvers.jax_setup import configure_jax_env, enable_x64

    configure_jax_env()
    enable_x64()
    from emr.tasks.parkour.costs import interpolate_q, quat_slerp, so3_log

    rng = np.random.default_rng(0)
    for rv in (rng.normal(size=3) * 0.8, np.zeros(3), np.array([1e-9, 0.0, 0.0]), np.array([0.0, 2.9, 0.0])):
        assert np.allclose(np.asarray(so3_log(Rotation.from_rotvec(rv).as_matrix())), rv, atol=1e-7)
    a, b = Rotation.from_rotvec([0.2, -0.1, 0.4]), Rotation.from_rotvec([-0.5, 0.3, 1.2])
    qa, qb = a.as_quat(scalar_first=True), -b.as_quat(scalar_first=True)  # the far sign: the short arc is taken
    mid = Rotation.from_quat(np.asarray(quat_slerp(qa, qb, 0.25)), scalar_first=True)
    want = a * Rotation.from_rotvec(0.25 * (a.inv() * b).as_rotvec())
    assert (mid.inv() * want).magnitude() < 1e-9
    q0 = np.concatenate([[0.0, 0.0, 1.0], qa, np.zeros(3)])
    q1 = np.concatenate([[1.0, 0.0, 1.0], qb, np.ones(3)])
    qs = np.asarray(interpolate_q(q0, q1, 0.5))
    assert np.allclose(qs[:3], [0.5, 0.0, 1.0]) and np.allclose(qs[7:], 0.5)
    assert np.linalg.norm(qs[3:7]) == pytest.approx(1.0)


def test_tangent_accel_and_banded_shift():
    from emr.tasks.parkour.anchors import _smooth_shift
    from emr.tasks.parkour.refine import tangent_accel

    t = np.linspace(0.0, 1.0, 40)
    q = np.zeros((40, 7 + 2))
    q[:, 0] = t**2
    q[:, 3:7] = Rotation.from_rotvec(np.outer(t, [0.0, 0.0, 0.6])).as_quat(scalar_first=True)  # a steady turn
    q[:, 7] = np.sin(3 * t)
    a = tangent_accel(q)
    assert np.allclose(a[1:-1, 0], 2 * (t[1] - t[0]) ** 2) and np.allclose(a[1:-1, 3:6], 0.0, atol=1e-12)
    assert np.allclose(a[1:-1, 6], np.diff(q[:, 7], 2)) and np.allclose(a[[0, -1]], 0.0)
    target = np.zeros((40, 3))
    target[15:25, 2] = 0.1
    weight = np.full(40, 1e-3)
    weight[15:25] = 1.0
    x = _smooth_shift(target, weight, np.full(40, 30.0), 0.02)  # with a decay of the shift
    assert 0.05 < x[20, 2] < 0.11 and abs(x[0, 2]) < 0.03
    assert np.abs(np.diff(x[:, 2], 2)).max() < 0.01 and np.allclose(x[:, :2], 0.0)


# ---------------------------------------------------------------------------- legacy bone frames, labels


@pytest.mark.parametrize("twist", [-95.0, 80.0])
def test_bone_frames_undo_a_twist_about_the_bone(twist):
    straight = parc_motion(*_bent_legs(), 120.0)
    twisted = parc_motion(*_bent_legs(twist_deg=twist), 120.0)
    assert np.allclose(twisted.positions, straight.positions)
    assert abs(parc_limb_twist(straight, "left_leg")[0]) < 1.0
    assert abs(abs(parc_limb_twist(twisted, "left_leg")[0]) - abs(twist)) < 1.0
    rebuilt = bone_limb_frames(twisted, flat_feet=False)
    for limb in ("left_leg", "right_leg"):
        deg, n = parc_limb_twist(rebuilt, limb)
        assert n == straight.num_frames and abs(deg) < 1.0
    thigh = PARC_JOINT_NAMES.index("left_thigh")
    assert np.allclose(rebuilt.rotations[:, thigh], straight.rotations[:, thigh], atol=1e-6)
    assert np.allclose(rebuilt.positions, twisted.positions)
    r = rebuilt.rotations.reshape(-1, 3, 3)
    assert np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-9) and np.allclose(np.linalg.det(r), 1.0)


def test_bone_frames_keep_the_rest_pose_and_flatten_feet_on_the_terrain():
    clip = _standing_clip(40, 0.3, _box())
    rebuilt = bone_limb_frames(clip.motion, clip.terrain, ankle_height=-PARC_SOLE_OFFSET)
    limbs = [PARC_JOINT_NAMES.index(n) for n in PARC_JOINT_NAMES if n not in ("pelvis", "torso", "head")]
    assert np.allclose(rebuilt.rotations[:, limbs], np.eye(3), atol=1e-6)
    # a toe-down foot standing on the box is turned flat; in the air it keeps its own pitch
    root, quat, jr = _bent_legs(4)
    jr[:, _j("left_foot")] = Rotation.from_rotvec([0.0, np.radians(30), 0.0]).as_quat()
    air = parc_motion(root + [0.0, 0.0, 0.5], quat, jr, 120.0)
    foot = PARC_JOINT_NAMES.index("left_foot")
    ground = parc_motion(root, quat, jr, 120.0)
    ankle_h = float(ground.positions[0, foot, 2])
    flat = bone_limb_frames(ground, None, ankle_height=ankle_h, flat_height=0.06)
    assert np.allclose(flat.rotations[0, foot] @ [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], atol=1e-6)
    lifted = bone_limb_frames(air, None, ankle_height=ankle_h, flat_height=0.06)
    shin = PARC_JOINT_NAMES.index("left_shin")
    assert np.allclose(lifted.rotations[:, foot], lifted.rotations[:, shin])


def test_terrain_normals_follow_slopes_and_skip_walls():
    n = 41
    ramp = Heightfield(np.linspace(0.0, 0.4, n)[:, None].repeat(n, 1), (0.0, 0.0), 0.05)  # 0.4 m over 2 m in x
    nr = terrain_normals(ramp, np.array([[1.0, 1.0]]))[0]
    assert np.allclose(nr, np.array([-0.2, 0.0, 1.0]) / np.linalg.norm([-0.2, 0.0, 1.0]), atol=1e-6)
    wall = terrain_normals(_box(), np.array([[0.6, 0.0], [1.2, 1.2]]))
    assert np.allclose(wall, [0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------------------------- contacts


def test_contact_labels_clean_and_lock():
    lab = np.array([0, 1, 0, 1, 1, 0, 0, 0, 1, 0], dtype=bool)
    assert intervals(lab) == [(1, 2), (3, 5), (8, 9)]
    assert clean_labels(lab, min_frames=2, fill_gaps=1).tolist() == [0, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    x = np.zeros((30, 3))
    x[:, 0] = np.linspace(0.0, 0.3, 30)
    c = np.zeros(30, dtype=bool)
    c[10:20] = True
    locked = lock_contact_targets(x, c, lock_frames=4, settle=2)
    assert np.allclose(locked[12:18], locked[14])  # held still inside the contact
    assert np.allclose(locked[:6], x[:6]) and np.allclose(locked[24:], x[24:])  # untouched away from it
    assert np.abs(np.diff(locked[:, 0])).max() < 0.05  # no jumps


def test_summarize_pools_by_frames_and_contacts():
    rows = [
        {
            "frames": 100,
            "pen_max_mm": 2.0,
            "pen_frames_pct": 1.0,
            "hand_contact_acc_pct": 50.0,
            "hand_contact_frames": 10,
            "solve_fps": 100.0,
            "self_min_mm": 3.0,
        },
        {
            "frames": 300,
            "pen_max_mm": 5.0,
            "pen_frames_pct": 0.0,
            "hand_contact_acc_pct": 100.0,
            "hand_contact_frames": 30,
            "solve_fps": 300.0,
            "self_min_mm": -1.0,
        },
    ]
    s = summarize(rows)
    assert s["frames"] == 400 and s["pen_max_mm"] == 5.0 and s["self_min_mm"] == -1.0
    assert s["pen_frames_pct"] == pytest.approx(0.25)
    assert s["hand_contact_acc_pct"] == pytest.approx(87.5)  # weighted by the contact frames
    assert s["solve_fps"] == pytest.approx(400 / (100 / 100 + 300 / 300))


# ------------------------------------------------------------------------------------------------ solver


@pytest.fixture(scope="module")
def engines():
    from emr.tasks.parkour import ParkourRetargeter

    cache = {}

    def get(robot):
        if robot not in cache:
            cache[robot] = ParkourRetargeter(robot)
        return cache[robot]

    return get


def _check_footholds(eng, prepared):
    """The planned foot anchors themselves: none on a face steeper than the wall limit (by its patch and by the
    anchor's own sole normal), and none on a slope turned more than ``max_turn_slope`` either way (the turn is
    signed; the foothold metrics' maximum is of the signed value)."""
    from emr.eval.parkour import WALL_FOOT_NZ

    seg, cap = prepared["scene"].seg, eng.config.anchors.max_turn_slope
    for an in prepared["anchors"]:
        if an.effector >= 2:
            continue
        patch = seg.patches[an.patch_id]
        assert patch.kind != "wall" and patch.normal[2] >= WALL_FOOT_NZ and an.normal[2] >= WALL_FOOT_NZ
        if patch.kind == "slope":
            assert abs(an.turned) <= cap + 1e-9


def _check(eng, res, prepared, hands=False):
    """The quality bar of a solved clip, with the honest metrics, the body tracking and the robot's own checks."""
    from emr.eval.parkour import (
        _JITTER_KEYS,
        SLOPE_TURN_FLAG_DEG,
        honest_metrics,
        robot_checks,
        tracking_metrics,
    )

    q = res.q
    assert np.isfinite(q).all() and q.shape == (len(prepared["frames"]["A"]), eng.model.robot.nq)
    m = {
        **robot_checks(res, eng),
        **tracking_metrics(res, prepared["clip"], eng),
        **honest_metrics(res, prepared["clip"]),
    }
    # the body stays with the human: nowhere held up behind an obstacle (the p95 bar of a whole clip is 120 mm and
    # ~10-15 deg; the vault test is 3 s around the obstacle alone, where root p95 is 101-129 mm and rot p95 <= 27.5 deg)
    assert m["root_pos_err_max_mm"] < 220.0 and m["root_pos_err_p95_mm"] < 150.0 and m["stuck_frames_pct"] == 0.0
    assert m["root_rot_err_p95_deg"] < 30.0 and 0.0 < m["body_mpjpe_mm"] < 150.0
    assert m["pen_mesh_max_mm"] <= 6.0 and m["pen_mutual_max_mm"] <= 10.0 and m["pen_swept_max_mm"] <= 10.0
    assert m["pen_frames_pct_10mm"] == 0.0
    assert m["semantic_foot_contact_acc_pct"] >= 92.0 and m["wrong_face_foot_pct"] < 3.0
    assert m["stance_drift_p95_mm"] < 10.0 and m["stance_yaw_drift_p95_deg"] < 3.0
    assert m["limit_frames_pct"] == 0.0 and m["self_frames_pct"] == 0.0
    # the planned footholds: no foot on a wall, no slope foot turned towards the fall line past 45 deg
    assert m["wall_foot_anchors"] == 0 and m.get("slope_foot_turn_max_deg", 0.0) <= SLOPE_TURN_FLAG_DEG
    _check_footholds(eng, prepared)
    assert np.isfinite([m[k] for k in _JITTER_KEYS]).all()
    if hands:
        assert m["semantic_hand_frames"] > 0 and m["semantic_hand_contact_acc_pct"] >= 80.0
        assert m["wrong_face_hand_pct"] < 5.0
    return m


@pytest.mark.parametrize("robot", [pytest.param(r, marks=_needs(r)) for r in ROBOTS])
def test_solver_stands_on_a_box_without_entering_it(engines, robot, tmp_path):
    eng = engines(robot)
    clip = _standing_clip(120, 0.3 - 0.04, _box())  # the human's soles are 4 cm inside the box
    prepared = eng.prepare(clip)
    scene = prepared["scene"]
    assert scene.labels[:, :2].all() and not scene.labels[:, 2:].any()  # feet on the box, hands free
    assert prepared["terrain"].hf.max() == pytest.approx(0.3 * scene.sigma)
    assert len(prepared["anchors"]) == 2 and all(a.fits and not a.relaxed for a in prepared["anchors"])
    q, info, timing = eng.solve(prepared)
    assert timing["frames"] == len(q) == 30 and timing["fps"] > 0
    assert info["frames"]["violation_max"].max() < 1e-3  # every frame ends with its hard rows met
    assert info["refine"]["accel_rms_after"] <= info["refine"]["accel_rms_before"] + 1e-9
    assert info["refine"]["swept_envelope_max_mm_after"] <= info["refine"]["swept_envelope_max_mm_before"] + 0.51
    res = eng.result(prepared, q, info, timing)
    m = _check(eng, res, prepared)
    assert m["sole_tilt_flat_p90_deg"] < 3.0 and m["sole_coverage_flat_pct"] > 80.0  # the soles lie on the top
    path = res.save(tmp_path / "box.npz")
    back = ParkourResult.load(path)
    assert np.array_equal(back.q, res.q) and np.array_equal(back.contacts, res.contacts)
    assert np.array_equal(back.terrain.hf, res.terrain.hf) and back.meta["task"] == "parkour"
    assert back.meta["config"] == f"parkour/parc_to_{robot}.json" and back.meta["solver"] == "parkour_sqp"
    assert back.meta["terrain_scale"] == pytest.approx(scene.sigma) and back.meta["terrain_scale_mode"] == "leg"
    # the semantic contacts, the convergence and the flags travel with the result
    anchors = back.meta["anchors"]
    assert {a["effector"] for a in anchors} == {"left_foot", "right_foot"}
    for a in anchors:
        patch = scene.seg.patches[a["patch_id"]]
        assert patch.kind == "support" and abs(patch.signed_distance(np.array(a["point"]))) < 0.005
        assert a["normal"][2] > 0.99 and a["mode"] == "flat" and a["relaxed"] is False and a["fits"] is True
    conv = back.meta["convergence"]
    assert conv["infeasible_frames"] == [] and conv["violation_max_mm"] < 1.0 and conv["iters_max"] >= 1
    assert back.meta["anchor_stats"]["relaxed"] == [] and "human_terrain_misfit" in back.meta
    assert "/" != json.dumps(back.meta)[0] and "/home" not in json.dumps(back.meta)  # no absolute path


@_needs("unitree_g1")
def test_terrain_scale_override_keeps_the_terrain_size(engines):
    from emr.tasks.parkour import ParkourRetargeter

    eng = ParkourRetargeter(engines("unitree_g1").model, terrain_scale=1.0, refine=False)
    prepared = eng.prepare(_standing_clip(40, 0.3, _box()))
    assert prepared["scene"].terrain_scale == 1.0 and prepared["terrain"].hf.max() == pytest.approx(0.3)
    assert prepared["scene"].labels[:, :2].all()
    # the anchors sit on the true-size box top
    assert all(abs(a.point[2] - 0.3) < 0.005 for a in prepared["anchors"])


@_needs("unitree_g1")
@needs_data
def test_solver_on_a_real_vault(engines):
    eng = engines("unitree_g1")
    clip = parc_ms.load_parkour_clip("PKO007_梯形越障_高_01_").slice(600, 960)  # run-up, vault, landing
    prepared = eng.prepare(clip)
    assert prepared["scene"].labels[:, 2:].any()  # a hand bears on the box
    hands = [a for a in prepared["anchors"] if a.effector >= 2]
    assert hands and all(prepared["scene"].seg.patches[a.patch_id].kind != "wall" for a in hands)  # on its top
    q, info, timing = eng.solve(prepared)
    _check(eng, eng.result(prepared, q, info, timing), prepared, hands=True)


@_needs("unitree_g1")
def test_the_root_keeps_its_pace_and_small_shortfalls_do_not_reject_a_step(engines):
    """The two mechanisms behind a frozen frame followed by a jump: the pose of a step is kept within the frame's
    pace of the previous pose, and a row short by less than the slack does not count in the merit."""
    import jax.numpy as jnp

    from emr.geometry.terrain import pack_heightfield
    from emr.tasks.parkour.solver import FRAME_KEYS

    eng = engines("unitree_g1")
    prepared = eng.prepare(_standing_clip(40, 0.0, _box(0.0)))
    fr_all, spec = prepared["frames"], eng.config.solver
    assert fr_all["step_cap"][0] > 1.0 and (fr_all["step_cap"][1:] <= spec.pace_max + 1e-12).all()
    assert (fr_all["step_cap"][1:] >= 0.25 * spec.pace_floor).all()
    assert (np.degrees(fr_all["rot_cap"][1:]) >= spec.turn_floor - 1e-9).all()
    eng.solver._kernel(pack_heightfield(prepared["terrain"], window=spec.sdf_window + 1)[0].shape)
    parts = eng.solver.parts
    q0 = jnp.asarray(prepared["q_init"])
    fr = {k: jnp.asarray(np.asarray(fr_all[k])[1]) for k in FRAME_KEYS}
    fr["q_prev"] = q0
    lo, hi = parts["joint_box"](fr)
    v = jnp.zeros(eng.model.robot.nv).at[0].set(0.5).at[5].set(1.0)  # half a metre and a radian in one step
    q1 = np.asarray(parts["retract"](q0, v, lo, hi, fr))
    moved = np.linalg.norm(q1[:3] - np.asarray(q0)[:3] - np.asarray(fr["step_ref"]))
    assert moved <= float(fr["step_cap"]) + 0.02  # (the pelvis vertex is a few centimetres from the root's origin)
    turn = 2.0 * np.arccos(min(abs(float(q1[3:7] @ np.asarray(q0)[3:7])), 1.0))
    assert turn <= float(fr["rot_cap"]) + 1e-6
    free = np.asarray(parts["retract"](q0, v, lo, hi))  # without a frame: the plain step
    assert np.linalg.norm(free[:3] - np.asarray(q0)[:3]) == pytest.approx(0.5, abs=1e-6)
    # the merit: a pose solved by stage 2 (its soles rest on the floor at the margin; stage 3 leaves them a cushion
    # above it) lowered by 0.2 mm costs no penalty, lowered by 2 mm it does
    from emr.tasks.parkour import ParkourRetargeter

    heights, meta = (jnp.asarray(x) for x in pack_heightfield(prepared["terrain"], window=spec.sdf_window + 1))
    lat = (jnp.zeros((4, 3)), jnp.zeros(4, dtype=bool))
    q, _, _ = ParkourRetargeter(eng.model, refine=False).solve(prepared)
    fr = {k: jnp.asarray(np.asarray(fr_all[k])[5]) for k in FRAME_KEYS}
    fr["q_prev"] = jnp.asarray(q[4])
    merit, obj, c, _ = parts["evaluate"](jnp.asarray(q[5]), fr, lat, heights, meta)
    assert float(np.asarray(c).min()) > -1e-4 and float(merit) == pytest.approx(float(obj))
    for drop, counted in ((0.0002, False), (0.002, True)):
        md, od, cd, _ = parts["evaluate"](jnp.asarray(q[5]).at[2].add(-drop), fr, lat, heights, meta)
        assert float(np.asarray(cd).min()) < -1e-4
        assert (float(md) - float(od) > 1e-9) == counted


@_needs("unitree_g1")
@needs_data
def test_no_frame_freezes_on_the_slope_course(engines):
    """The passage that froze for four frames and then jumped 0.3 m (a flight between two slope blocks, the swing
    foot sliding along a wedge): every frame moves, and the root keeps its pace. Its slope footholds: V4 turned a
    foot anchor here 65 deg towards the fall line; V5 turns none past ``max_turn_slope`` (25 deg) either way, and
    no foot is anchored on a wall."""
    from emr.eval.parkour import SLOPE_TURN_FLAG_DEG, honest_metrics, tracking_metrics

    eng = engines("unitree_g1")
    clip = parc_ms.load_parkour_clip("PKO010_斜面跑酷_04_").slice(4 * 120, 4 * 180)
    prepared = eng.prepare(clip)
    q, info, timing = eng.solve(prepared)
    res = eng.result(prepared, q, info, timing)
    conv = res.meta["convergence"]
    assert conv["frozen_frames"] == 0 and conv["infeasible_frames"] == []
    m = tracking_metrics(res, prepared["clip"], eng)
    assert m["frozen_frames"] == 0 and m["root_step_over_200mm_frames"] == 0
    assert m["root_step_max_mm"] <= 160.0 and m["root_step_ratio_max"] <= 2.5 and m["root_offset_step_max_mm"] <= 90.0
    h = honest_metrics(res, prepared["clip"])
    assert h["slope_foot_anchors"] >= 2 and h["slope_foot_turn_max_deg"] <= SLOPE_TURN_FLAG_DEG
    assert h["slope_foot_turn_over_45deg_anchors"] == 0 and h["wall_foot_anchors"] == 0
    _check_footholds(eng, prepared)
    seg = prepared["scene"].seg
    slope_turns = [
        abs(a.turned) for a in prepared["anchors"] if a.effector < 2 and seg.patches[a.patch_id].kind == "slope"
    ]
    assert len(slope_turns) >= 2 and max(slope_turns) <= eng.config.anchors.max_turn_slope


@_needs("unitree_g1")
@needs_data
def test_no_foot_is_anchored_on_a_wall_on_the_combined_course(engines):
    """The combined run, where V4 set two soles upright on walls (``test_parkour_eval.py``): its left foot at frames
    275 - 304 pressed on the steep upper band of a curved ramp (64 deg), its right foot at 382 - 394 beside the
    vertical side of a 1.3 m box. V5's stage 1 anchors the first on that band, a slope, and lets the second go (its
    shin does not push into the side, or it hangs below a body on the top): no foot anchor on a wall."""
    from emr.eval.parkour import WALL_FOOT_NZ, foothold_metrics
    from emr.geometry.terrain import STEEP_DEG

    eng = engines("unitree_g1")
    prepared = eng.prepare(parc_ms.load_parkour_clip("PKO015_组合跑_01_"))
    seg = prepared["scene"].seg
    _check_footholds(eng, prepared)
    kinds = {e.name: e.kind for e in eng.config.effectors}
    m = foothold_metrics([a.to_dict() for a in prepared["anchors"]], seg, kinds)
    assert m["foot_anchors"] >= 20 and m["wall_foot_anchors"] == 0 and m["slope_foot_anchors"] >= 5

    def overlapping(effector, a, b):
        return [an for an in prepared["anchors"] if an.effector == effector and an.start < b and an.stop > a]

    (ramp,) = overlapping(0, 275, 304)
    band = seg.patches[ramp.patch_id]
    assert band.kind == "slope" and STEEP_DEG < band.tilt_deg < 72.5 and ramp.normal[2] >= WALL_FOOT_NZ
    assert all(seg.patches[an.patch_id].kind != "wall" for an in overlapping(1, 382, 394))


@_needs("unitree_g1")
def test_stage2_acceleration_rows_weigh_a_reversal_per_joint_class(engines):
    """Stage 2's acceleration rows: the change of a frame's step from the previous frame's step, weighted
    ``accel``, times ``accel_distal`` on the ankles and wrists (the posture joints), ``accel_yaw`` on the hips' and
    the waist's yaw, ``accel_root`` on the root (its translation counted with ``ROOT_SCALE`` radians a metre), and
    none in the first two frames. Only the pose before the previous one differs between the evaluations below, so
    the objective changes by those rows alone: ``0.5 * accel * scale * step change ** 2``."""
    import jax
    import jax.numpy as jnp

    from emr.geometry.terrain import pack_heightfield
    from emr.tasks.parkour.costs import ROOT_SCALE
    from emr.tasks.parkour.solver import FRAME_KEYS

    eng = engines("unitree_g1")
    w, spec = eng.config.weights, eng.config.solver
    assert w.accel > 0 and w.accel_distal > 1 and w.accel_yaw > 1 and w.accel_root > 0
    prepared = eng.prepare(_standing_clip(40, 0.0, _box(0.0)))
    fr_all = prepared["frames"]
    acc_w = np.asarray(fr_all["acc_w"])
    assert np.allclose(acc_w[:2], 0.0) and np.allclose(acc_w[2:], w.accel)
    assert np.allclose(fr_all["acc_root"], w.accel_root)
    names = list(eng.model.joint_names)
    scale = np.asarray(eng.solver.statics.acc_scale)
    classes = {
        "left_knee_joint": 1.0, "right_shoulder_pitch_joint": 1.0, "left_ankle_pitch_joint": w.accel_distal,
        "right_wrist_yaw_joint": w.accel_distal, "left_hip_yaw_joint": w.accel_yaw, "waist_yaw_joint": w.accel_yaw,
    }  # fmt: skip
    for name, want in classes.items():
        assert scale[names.index(name)] == pytest.approx(want), name
    heights, meta = (jnp.asarray(x) for x in pack_heightfield(prepared["terrain"], window=spec.sdf_window + 1))
    eng.solver._kernel(np.asarray(heights).shape)
    evaluate = jax.jit(eng.solver.parts["evaluate"])
    lat = (jnp.zeros((4, 3)), jnp.zeros(4, dtype=bool))
    q0 = np.asarray(prepared["q_init"], dtype=np.float64)
    nq_fb, delta = 7, 0.01

    def objective(t, q_prev2):
        fr = {k: jnp.asarray(np.asarray(fr_all[k])[t]) for k in FRAME_KEYS}
        fr["q_prev"], fr["q_prev2"] = jnp.asarray(q0), jnp.asarray(q_prev2)
        return float(evaluate(jnp.asarray(q0), fr, lat, heights, meta)[1])

    base = objective(5, q0)  # held still: no step, no change of step
    for name, want in classes.items():
        back = q0.copy()
        back[nq_fb + names.index(name)] -= delta  # it stepped delta into the previous frame, then stopped
        assert objective(5, back) - base == pytest.approx(0.5 * w.accel * want * delta**2, rel=1e-5), name
    back = q0.copy()
    back[0] -= delta  # the root stepped 1 cm into the previous frame, then stopped
    want = 0.5 * w.accel * w.accel_root * (ROOT_SCALE * delta) ** 2
    assert objective(5, back) - base == pytest.approx(want, rel=1e-5)
    assert objective(1, back) == pytest.approx(objective(1, q0), abs=1e-9)  # no rows in the first two frames


def test_the_guard_takes_frames_back_along_a_raised_cosine():
    """Stage 3's guard moves a frame part of the way back to stage 2 with a share ``alpha`` that dips there and
    returns to 1 along a raised cosine of ``blend_frames`` frames on either side: no seam, never above the share
    asked for, and the lower of two ramps where they overlap. ``blend`` moves the joints and root linearly and the
    root's rotation along the geodesic."""
    from emr.tasks.parkour.config import RefineSpec
    from emr.tasks.parkour.refine import blend, ramp

    width = RefineSpec().blend_frames
    assert width >= 3.0
    target = np.ones(40)
    target[20] = 0.0
    alpha = ramp(target, width)
    dist = np.abs(np.arange(40) - 20)
    assert np.allclose(alpha, np.where(dist < width, 0.5 - 0.5 * np.cos(np.pi * dist / width), 1.0))
    assert np.abs(np.diff(alpha)).max() <= np.pi / (2.0 * width) + 1e-12  # the cosine's steepest slope: no seam
    one = np.ones(40)
    t1, t2 = one.copy(), one.copy()
    t1[10], t2[14] = 0.5, 0.0  # a frame half way back and one all the way, four frames apart
    both = np.minimum(t1, t2)
    alpha = ramp(both, width)
    assert np.allclose(alpha, np.minimum(ramp(t1, width), ramp(t2, width))) and (alpha <= both + 1e-12).all()
    assert alpha[10] == pytest.approx(0.5) and alpha[14] == 0.0 and np.allclose(alpha[[0, -1]], 1.0)
    assert np.allclose(ramp(both, 0.3), both)  # under one frame wide: the frames alone
    assert np.array_equal(ramp(one, width), one)
    # blend: the share alpha of the way from q_a to q_b
    qa = np.zeros((3, 9))
    qa[:, 3] = 1.0
    qb = qa.copy()
    qb[:, 0], qb[:, 7:] = 1.0, 0.4
    qb[:, 3:7] = Rotation.from_rotvec([0.0, 0.0, np.pi / 2]).as_quat(scalar_first=True)
    out = blend(qa, qb, np.array([0.0, 0.5, 1.0]))
    assert np.allclose(out[0], qa[0]) and np.allclose(out[2, :3], qb[2, :3]) and np.allclose(out[2, 7:], qb[2, 7:])
    assert np.allclose(out[1, :3], [0.5, 0.0, 0.0]) and np.allclose(out[1, 7:], 0.2)
    half = Rotation.from_quat(out[1, 3:7], scalar_first=True)
    assert (half.inv() * Rotation.from_rotvec([0.0, 0.0, np.pi / 4])).magnitude() < 1e-9


def _arm_buzz(eng, q: np.ndarray, amp: float) -> np.ndarray:
    """``q`` with a sawtooth of ``amp`` rad on the shoulders' pitch and the elbows (arms in the air: no terrain)."""
    names = list(eng.model.joint_names)
    out = q.copy()
    saw = amp * (-1.0) ** np.arange(len(q))
    for name in ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_elbow_joint", "right_elbow_joint"):
        out[:, 7 + names.index(name)] += saw
    return out


def _swept_dense(eng, terrain, q: np.ndarray, substeps: int) -> np.ndarray:
    """Per frame the deepest penetration of the dense visual meshes (what the evaluation measures) at the frame and
    between it and its neighbours."""
    from emr.eval.parkour import interpolate_configurations
    from emr.tasks.parkour.refine import dense_depth

    depth = dense_depth(eng, terrain, q)
    gap = dense_depth(eng, terrain, interpolate_configurations(q, substeps)).reshape(len(q) - 1, -1).max(axis=1)
    depth[:-1] = np.maximum(depth[:-1], gap)
    depth[1:] = np.maximum(depth[1:], gap)
    return depth


@pytest.fixture(scope="module")
def box_stage2(engines):
    """A G1 engine without stage 3, the standing box clip prepared for it and its stage 2 trajectory."""
    from emr.tasks.parkour import ParkourRetargeter

    eng = ParkourRetargeter(engines("unitree_g1").model, refine=False)
    prepared = eng.prepare(_standing_clip(120, 0.3 - 0.04, _box()))
    q2, _, _ = eng.solve(prepared)  # stage 2 only
    return eng, prepared, q2


@_needs("unitree_g1")
def test_stage3_rounds_smooth_a_buzzing_trajectory_without_deepening_its_penetration(box_stage2):
    """Stage 3 on a stage 2 trajectory of the standing box clip with a 0.03 rad sawtooth on the arms: ``passes``
    (3) rounds of smoothing and projection onto the hard rows take the buzz out, the evaluation's jitter metrics
    fall, and the guard keeps every frame's penetration (dense meshes, at the frames and between them) at stage 2's
    plus ``guard_tol``. Each round's smoothing alone takes most of the buzz out and holds the planted soles."""
    from emr.eval.parkour import jitter_metrics
    from emr.tasks.parkour.refine import _fk, accel_rms, refine, smooth

    eng, prepared, q2 = box_stage2
    spec = eng.config.refine
    assert spec.passes == 3 and spec.blend_frames > 1.0
    noisy = _arm_buzz(eng, q2, 0.03)
    fps, on = float(eng.config.fps), np.asarray(prepared["frames"]["on"], dtype=bool)
    assert on[:, :2].all()
    # one round's smoothing: the buzz mostly gone, the soles where the round's start put them
    sm = smooth(eng, noisy, on, spec)
    assert accel_rms(sm, fps) < 0.3 * accel_rms(noisy, fps)
    st = eng.solver.statics

    def soles(q):
        tf = _fk(eng, q)[:, st.eff_joint[:2]]
        return tf[..., None, :3, 3] + np.einsum("teab,ekb->teka", tf[..., :3, :3], st.eff_corners[:2])

    assert np.linalg.norm(soles(sm) - soles(noisy), axis=-1).max() < 0.002
    # the whole stage
    out, info, _ = refine(eng, prepared, noisy)
    assert info["passes"] == spec.passes and np.isfinite(out).all() and out.shape == noisy.shape
    assert info["accel_rms_after"] < 0.3 * info["accel_rms_before"]
    assert info["accel_rms_before"] == pytest.approx(accel_rms(noisy, fps))
    before, after = jitter_metrics(noisy, fps), jitter_metrics(out, fps)
    assert before["vel_flip_frames_pct"] > 90.0 and after["vel_flip_frames_pct"] < 0.25 * before["vel_flip_frames_pct"]
    assert after["ddq_max_dps2"] < 0.5 * before["ddq_max_dps2"]
    terrain = prepared["terrain"]
    base = _swept_dense(eng, terrain, noisy, spec.substeps)
    assert (_swept_dense(eng, terrain, out, spec.substeps) <= base + spec.guard_tol + 1e-9).all()
    assert info["swept_envelope_max_mm_after"] <= info["swept_envelope_max_mm_before"] + 1e3 * spec.guard_tol + 1e-9


@_needs("unitree_g1")
def test_traj_opt_smooths_a_buzzing_trajectory_and_keeps_its_hard_rows(engines, box_stage2):
    """Stage 3 (V6, :mod:`.traj_opt`) on stage 2's trajectory of the standing box clip with a 0.03 rad sawtooth on
    the arms: the banded augmented-Lagrangian Gauss-Newton takes the buzz out (the evaluation's jitter metrics
    fall), the planted soles stay where they are (zero slip), no frame enters the box deeper than stage 2 (dense
    meshes, at the frames and between them) plus a millimetre, and the joints keep their limits. The default engine
    runs it as stage 3; ``refine=False`` leaves stage 3 out (the fixture's engine)."""
    from emr.eval.parkour import jitter_metrics
    from emr.tasks.parkour.refine import _fk
    from emr.tasks.parkour.traj_opt import TrajectoryOptimizer, optimize

    eng, prepared, q2 = box_stage2
    assert eng.stage3 is None and engines("unitree_g1").stage3 == "traj_opt"
    assert engines("unitree_g1").stage2_iters == engines("unitree_g1").config.solver.warm_iters
    noisy = _arm_buzz(eng, q2, 0.03)
    fps = float(eng.config.fps)
    out, info, timing = TrajectoryOptimizer(eng).optimize(prepared, noisy)
    assert info["method"] == "traj_opt" and np.isfinite(out).all() and out.shape == noisy.shape
    assert info["accel_rms_after"] < 0.2 * info["accel_rms_before"] and timing["compile_s"] >= 0.0
    before, after = jitter_metrics(noisy, fps), jitter_metrics(out, fps)
    assert before["vel_flip_frames_pct"] > 90.0 and after["vel_flip_frames_pct"] < 5.0
    assert after["ddq_max_dps2"] < 0.2 * before["ddq_max_dps2"]
    st = eng.solver.statics

    def soles(q):
        tf = _fk(eng, q)[:, st.eff_joint[:2]]
        return tf[..., None, :3, 3] + np.einsum("teab,ekb->teka", tf[..., :3, :3], st.eff_corners[:2])

    assert np.linalg.norm(soles(out) - soles(q2), axis=-1).max() < 0.005
    terrain = prepared["terrain"]
    base = _swept_dense(eng, terrain, q2, 4)
    assert (_swept_dense(eng, terrain, out, 4) <= base + 0.001).all()
    assert (out[:, 7:] >= eng.q_min - 1e-9).all() and (out[:, 7:] <= eng.q_max + 1e-9).all()
    # the module's entry point keeps one optimiser per engine (its kernels compile once per terrain shape)
    q3, info3, _ = optimize(eng, prepared, q2)
    assert eng._traj_opt is not None and info3["windows"] == [[0, len(q2)]] and np.isfinite(q3).all()


@_needs("unitree_g1")
def test_sparse_hard_matches_dense_jax_hard_terms(box_stage2):
    """Stage 3's sparse hard-row evaluator (:class:`SparseHardTerms`) matches exact JAX ``costs.hard_values`` and
    ``costs.hard_rows`` (penalty values, Gauss-Newton Hessians, and gradients) to machine precision."""
    import jax.numpy as jnp

    from emr.geometry.terrain import pack_heightfield
    from emr.tasks.parkour import costs
    from emr.tasks.parkour.traj_opt import _FRAME_KEYS, TrajectoryOptimizer

    eng, prepared, q2 = box_stage2
    opt = TrajectoryOptimizer(eng)
    sh = opt._sparse
    frames, terrain = prepared["frames"], prepared["terrain"]
    n = 6
    q = q2[:n].copy()
    q[:, 2] -= 0.008  # sink 8 mm so env, substep, sole, and capsule rows are active
    qp = np.concatenate([q[:1], q[:-1]])
    fr = {k: np.asarray(frames[k][:n]) for k in _FRAME_KEYS}
    fr["sub_on"] = np.ones(n, dtype=bool)
    fr["sub_on"][0] = False
    cush = np.full(n, float(opt.spec.cushion))
    heights, meta = pack_heightfield(terrain, window=eng.config.solver.sdf_window + 1)
    tbl = sh.terrain_tables(terrain, heights, meta)
    tfs_main = sh.fk_batch(q)
    rho = 20000.0
    got = sh.evaluate(q, qp, tfs_main, fr, cush, tbl, rho, linear=True)

    # Exact dense JAX reference per frame
    robot, st, sc, spec = eng.model.robot, eng.solver.statics, eng.solver.sc, eng.config.solver
    h_j, m_j = jnp.asarray(heights), jnp.asarray(meta)
    coef = [np.zeros(len(st.env_keep))]
    for k in range(1, spec.substeps + 1):
        s = k / (spec.substeps + 1.0)
        coef.append(np.full(len(st.sub_keep), (1.0 - s) / s))
    rest = 8 + len(st.cap_joint) + len(st.hull_joint) * spec.edge_rows
    n_sc = min(spec.self_rows, int(np.asarray(sc.pairs).shape[0])) if sc is not None else 0
    coef.append(np.zeros(rest + n_sc))
    sub_ratio = np.concatenate(coef)
    gain = np.ones(len(sub_ratio))
    if n_sc:
        gain[-n_sc:] = float(opt.spec.self_gain)

    for t in range(n):
        fr_t = {k: jnp.asarray(fr[k][t]) for k in fr}
        fr_t["q_prev"] = jnp.asarray(qp[t])
        c, cache = costs.hard_values(robot, st, sc, spec, jnp.asarray(q[t]), fr_t, h_j, m_j, need_grad=True)
        jac = np.asarray(costs.hard_rows(robot, st, sc, spec, fr_t, cache, heights=h_j, meta=m_j))
        c_np = np.asarray(c)
        viol = np.maximum(cush[t] - c_np, 0.0)
        act = viol > 0.0
        w_r = rho * gain * act
        f_ref = float(0.5 * np.sum(w_r * viol * viol))
        assert got["f_pen"][t] == pytest.approx(f_ref, rel=1e-11, abs=1e-11)
        assert np.allclose(got["h_tt"][t], (jac * w_r[:, None]).T @ jac, rtol=1e-10, atol=1e-9)
        assert np.allclose(got["g_t"][t], -(w_r * viol) @ jac, rtol=1e-10, atol=1e-9)
        if t > 0:
            jp = jac * sub_ratio[:, None]
            assert np.allclose(got["h_pp"][t], (jp * w_r[:, None]).T @ jp, rtol=1e-10, atol=1e-9)
            assert np.allclose(got["h_tp"][t], (jac * w_r[:, None]).T @ jp, rtol=1e-10, atol=1e-9)
            assert np.allclose(got["g_p"][t], -(w_r * viol) @ jp, rtol=1e-10, atol=1e-9)


@_needs("unitree_g1")
def test_stage3_guard_takes_back_a_flagged_frame_and_a_sunk_one_smoothly(box_stage2):
    """The guard on a refined trajectory (stage 2's with the arms moved smoothly): a frame whose projection was
    flagged goes back to stage 2 along the raised cosine and the rest stays refined; frames that sink 3 cm into the
    box top go back until no frame is deeper than stage 2 plus ``guard_tol``, with the share continuous, the frames
    far from them untouched, and no frame out of stage 2's pace."""
    from emr.tasks.parkour.refine import blend, guard, out_of_pace, ramp

    eng, prepared, q2 = box_stage2
    spec = eng.config.refine
    frames, terrain = prepared["frames"], prepared["terrain"]
    t_len = len(q2)
    names = list(eng.model.joint_names)
    q = q2.copy()
    bump = 0.2 * np.sin(np.linspace(0.0, np.pi, t_len))  # the arms raised and lowered: smooth, clear of the terrain
    for name in ("left_shoulder_roll_joint", "right_shoulder_roll_joint"):
        q[:, 7 + names.index(name)] += bump * (1.0 if name.startswith("left") else -1.0)
    base = _swept_dense(eng, terrain, q2, spec.substeps)
    pace2 = out_of_pace(eng, frames, q2)
    flagged = np.zeros(t_len, dtype=bool)
    flagged[15] = True
    out, alpha, depth, why = guard(eng, frames, terrain, q2, q, flagged, spec, base, pace2)
    assert why == {"flagged": 1, "penetration": 0, "pace": 0, "self": 0}
    assert np.allclose(alpha, ramp(np.where(flagged, 0.0, 1.0), spec.blend_frames))
    assert np.allclose(out, blend(q2, q, alpha)) and np.allclose(out[15], q2[15])
    far = np.abs(np.arange(t_len) - 15) >= spec.blend_frames
    assert np.allclose(out[far], q[far]) and (depth <= base + spec.guard_tol + 1e-9).all()
    # sunk 3 cm into the box top for three frames
    sunk = q.copy()
    sunk[10:13, 2] -= 0.03
    out, alpha, depth, why = guard(eng, frames, terrain, q2, sunk, np.zeros(t_len, dtype=bool), spec, base, pace2)
    assert why["penetration"] >= 3 and alpha[10:13].max() < 1.0
    assert (depth <= base + spec.guard_tol + 1e-9).all()
    assert (_swept_dense(eng, terrain, out, spec.substeps) <= base + spec.guard_tol + 1e-9).all()
    assert np.abs(np.diff(alpha)).max() <= np.pi / (2.0 * spec.blend_frames) + 1e-9  # no seam
    assert np.allclose(alpha[:3], 1.0) and np.allclose(alpha[21:], 1.0) and np.allclose(out[21:], sunk[21:])
    assert not (out_of_pace(eng, frames, out, spec.pace_tol) & ~pace2).any()


@_needs("unitree_g1")
def test_direct_fast_opt_retract_and_end_to_end_box_solve(engines, box_stage2):
    """Single-stage direct global trajectory optimisation (default ``TrajOptSpec.direct=True``, ``--no-direct``):
    - default ``direct`` is ``True`` in 0.2.4, with ``direct=False`` selecting the two-stage solver;
    - ``retract_fast`` matches ``frax.robot.integrate`` on manifold steps;
    - ``DirectParkourOptimizer`` solves the standing-on-box clip in a single stage with zero penetration,
      joint limits respected, low acceleration, and finite timing metadata."""
    from emr.eval.parkour import jitter_metrics
    from emr.tasks.parkour import ParkourRetargeter
    from emr.tasks.parkour.fast_opt import DirectParkourOptimizer, retract_fast

    eng_default = engines("unitree_g1")
    assert eng_default.config.traj_opt.direct is True
    eng_two_stage = ParkourRetargeter(eng_default.model, direct=False)
    assert eng_two_stage.config.traj_opt.direct is False

    eng, prepared, q2 = box_stage2
    # 1. retract_fast matches robot.integrate up to quaternion sign
    rng = np.random.default_rng(42)
    step = rng.normal(scale=0.05, size=(len(q2), eng.model.robot.nv))
    q_fast = retract_fast(q2, step, eng.q_min, eng.q_max)
    for t in (0, len(q2) // 2, len(q2) - 1):
        q_ref = np.array(eng.model.robot.integrate(q2[t], step[t], 1.0), copy=True)
        q_ref[7:] = np.clip(q_ref[7:], eng.q_min, eng.q_max)
        assert np.allclose(q_fast[t, :3], q_ref[:3], atol=1e-12)
        assert abs(float(np.dot(q_fast[t, 3:7], q_ref[3:7]))) > 1.0 - 1e-12
        assert np.allclose(q_fast[t, 7:], q_ref[7:], atol=1e-12)

    # 2. DirectParkourOptimizer solves the synthetic standing-on-box clip cleanly in one stage
    eng_direct = ParkourRetargeter("unitree_g1", direct=True)
    assert eng_direct.config.traj_opt.direct is True
    q_out, info, timing = eng_direct.solve(prepared)
    assert info["refine"]["method"] == "direct_traj_opt"
    assert "swept_envelope_max_mm_before" in info["refine"] and "swept_envelope_max_mm_after" in info["refine"]
    assert timing["refine_s"] == 0.0 and timing["solve_s"] > 0.0 and timing["fps"] > 0.0
    assert np.isfinite(q_out).all() and q_out.shape == q2.shape
    assert (q_out[:, 7:] >= eng.q_min - 1e-9).all() and (q_out[:, 7:] <= eng.q_max + 1e-9).all()
    assert (_swept_dense(eng, prepared["terrain"], q_out, 4) <= 0.002).all()
    jm = jitter_metrics(q_out, float(eng.config.fps))
    assert jm["vel_flip_frames_pct"] <= 6.0 and jm["accel_rms_rads2"] <= 10.0
    assert isinstance(eng_direct._direct_opt, DirectParkourOptimizer)


@pytest.fixture(scope="module")
def direct_opt(engines):
    """A direct optimizer of the G1 engine, shared by the tests below (its kernels compile once); a test that
    changes ``opt.spec`` changes only its host-side fields (windows, spike and polish thresholds)."""
    from emr.tasks.parkour.fast_opt import DirectParkourOptimizer

    return DirectParkourOptimizer(engines("unitree_g1"))


def test_direct_spike_spans_and_repair_guard():
    """The direct solver's spike repair, host side: joint accelerations (rad/s^2, second differences of the
    joints times fps^2) above ``direct_spike`` group into spans widened 45 frames back (never into a window's
    fixed frames) and 15 on; groups more than 50 frames apart get their own span. A repair is kept only when its
    worst acceleration over the spans falls below 80 % of the old one and the root keeps to its planned path."""
    from emr.tasks.parkour.fast_opt import _joint_accel, _repair_accepted, _spike_spans

    fps, n = 30.0, 200
    q = np.zeros((n, 10))
    q[100, 7] = 0.2  # a one-frame bump: |ddq| 180, 360, 180 rad/s^2 at frames 99-101
    ddq = _joint_accel(q, fps)
    assert ddq.shape == (n - 2,) and np.isclose(ddq.max(), 0.4 * fps**2) and np.isclose(ddq[98], 0.2 * fps**2)
    assert _spike_spans(ddq, 1e9, 0, n) == [] and _spike_spans(ddq, 400.0, 0, n) == []
    assert _spike_spans(ddq, 95.0, 0, n) == [(98 - 45, 100 + 15)]
    assert _spike_spans(ddq, 200.0, 0, n) == [(99 - 45, 99 + 15)]
    q[190, 8] = -0.2  # a second bump 90 frames on: its own span, clipped at the end of the window
    ddq2 = _joint_accel(q, fps)
    assert _spike_spans(ddq2, 95.0, 60, n) == [(60, 115), (188 - 45, n)]
    spans = _spike_spans(ddq, 95.0, 0, n)
    root = np.full(n, 0.05)
    smooth = ddq.copy()
    smooth[95:105] = 30.0
    assert _repair_accepted(ddq, smooth, spans, root, root)
    assert not _repair_accepted(ddq, 0.9 * ddq, spans, root, root)  # the spike must fall below 80 %
    assert not _repair_accepted(ddq, smooth, spans, root, root + 0.15)  # the root may not leave its path
    far = root.copy()
    far[:3] = 0.3  # 1.5 % of the frames beyond 25 cm
    assert not _repair_accepted(ddq, smooth, spans, root, far)
    assert not _repair_accepted(ddq, smooth, [], root, root)


@_needs("unitree_g1")
def test_direct_spike_repair_runs_and_reports_on_the_box_clip(direct_opt, box_stage2):
    """End to end on the standing box clip: no spike repair at the default ``direct_spike`` (95 rad/s^2); with a
    threshold below the clip's own accelerations the repair re-initialises and re-solves the spans and reports
    each try (a full re-init, then, if the guard rejects it, one with the root kept); a kept repair changes the
    trajectory, rejected ones leave it as the plain solve made it."""
    import dataclasses

    from emr.tasks.parkour.fast_opt import _joint_accel

    _, prepared, _ = box_stage2
    spec = direct_opt.spec
    try:
        direct_opt.spec = dataclasses.replace(spec, direct_polish_span=0)
        q0, info0, _ = direct_opt.solve(prepared)
        assert info0["refine"]["spike_repairs"] == []
        low = float(_joint_accel(q0, 30.0).max()) * 0.5
        direct_opt.spec = dataclasses.replace(direct_opt.spec, direct_spike=low)
        q1, info1, timing = direct_opt.solve(prepared)
    finally:
        direct_opt.spec = spec
    reps = info1["refine"]["spike_repairs"]
    assert [r["start"] for r in reps] in (["reinit"], ["reinit", "root_kept"])
    assert all(r["spans"] == reps[0]["spans"] and r["ddq_before"] > low for r in reps)
    assert [r["accepted"] for r in reps[:-1]] == [False] * (len(reps) - 1)
    assert np.isfinite(q1).all() and timing["solve_s"] > 0.0
    if reps[-1]["accepted"]:
        assert not np.array_equal(q1, q0)
    else:
        assert len(reps) == 2 and np.array_equal(q1, q0)


@_needs("unitree_g1")
def test_direct_windows_join_smoothly_at_their_seams(engines, direct_opt):
    """Short windows (``direct_window`` 128 over the 300-frame standing box clip: four windows overlapping by 60
    frames, each starting from 3 frames the previous one settled) solve to the same clean motion as one window:
    no jump or acceleration spike at the seams, no penetration, the joint limits kept."""
    import dataclasses

    from emr.eval.parkour import jitter_metrics
    from emr.tasks.parkour.fast_opt import _joint_accel

    eng = engines("unitree_g1")
    prepared = eng.prepare(_standing_clip(1200, 0.3 - 0.04, _box()))
    spec = direct_opt.spec
    try:
        q_one, info_one, _ = direct_opt.solve(prepared)
        direct_opt.spec = dataclasses.replace(spec, window_size=64, direct_window=128)
        q_win, info_win, _ = direct_opt.solve(prepared)
    finally:
        direct_opt.spec = spec
    t_len = len(q_one)
    assert t_len == 300 and info_one["refine"]["windows"] == [[0, 300]]
    wins = info_win["refine"]["windows"]
    assert wins == [[0, 128], [68, 196], [136, 264], [204, 300]]
    assert np.isfinite(q_win).all() and q_win.shape == q_one.shape
    assert (q_win[:, 7:] >= eng.q_min - 1e-9).all() and (q_win[:, 7:] <= eng.q_max + 1e-9).all()
    assert (_swept_dense(eng, prepared["terrain"], q_win, 4) <= 0.002).all()
    ddq_one, ddq_win = _joint_accel(q_one, 30.0), _joint_accel(q_win, 30.0)
    seams = np.zeros(t_len, dtype=bool)  # the frames around each window's first free frame
    for s, _ in wins[1:]:
        seams[max(s - 6, 0) : s + 4] = True
    # A jump at a seam is an acceleration spike (0.1 rad in one frame is 90 rad/s^2; the spike repair starts at
    # 95). Short windows may settle a weakly pinned joint (a shoulder yaw) elsewhere than their neighbour, which
    # reads as a smooth swing across the seam (a few rad/s^2, about 1.3 rad/s here), not as a jump.
    assert ddq_win[seams[1:-1]].max() <= max(2.0 * ddq_one.max(), 10.0)
    vel = np.abs(np.diff(q_win[:, 7:], axis=0)).max(axis=1) * 30.0  # [T - 1] rad/s, into frame t + 1
    assert vel[seams[1:]].max() <= 2.0
    assert np.abs(q_win[:, :3] - q_one[:, :3]).max() <= 0.02
    jm = jitter_metrics(q_win, float(eng.config.fps))
    assert jm["vel_flip_frames_pct"] <= 6.0 and jm["accel_rms_rads2"] <= 10.0


def test_parkour_cli_direct_flag(monkeypatch, tmp_path):
    """``scripts/retarget/parkour.py --no-direct`` builds its engine with ``direct=False`` (``--direct`` with True,
    neither: the config's)."""
    import importlib.util

    import torch

    from emr import paths

    script = paths.REPO_ROOT / "scripts" / "retarget" / "parkour.py"
    spec = importlib.util.spec_from_file_location("emr_test_parkour_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    base = ["--robot", "unitree_g1", "--clips", "x"]
    assert cli.parse_args(base).direct is None
    assert cli.parse_args([*base, "--direct"]).direct is True
    args = cli.parse_args([*base, "--no-direct"])
    assert args.direct is False

    made = []

    class Fake:
        def __init__(self, *a, **kw):
            made.append(kw)

    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(paths, "use_relative_warning_paths", lambda: None)
    monkeypatch.setattr("emr.tasks.parkour.ParkourRetargeter", Fake)
    assert cli._worker(args, [], str(tmp_path)) == [] and made[0]["direct"] is False


@_needs("unitree_g1")
def test_no_direct_flag_selects_the_two_stage_solver(monkeypatch, engines):
    """A :class:`ParkourRetargeter` built with ``direct=False`` solves with stage 2 and the trajectory optimisation
    of stage 3 instead of :mod:`~emr.tasks.parkour.fast_opt`."""
    from emr.tasks.parkour import ParkourRetargeter, fast_opt, traj_opt

    eng = ParkourRetargeter(engines("unitree_g1").model, direct=False)
    assert eng.config.traj_opt.direct is False and eng.stage3 == "traj_opt"
    t_len = 12
    q2 = np.zeros((t_len, eng.model.robot.nq))
    calls = []
    monkeypatch.setattr(fast_opt, "solve", lambda *a: pytest.fail("the direct solver ran"))
    stage2 = (q2, {}, {"solve_s": 1.0, "compile_s": 0.0})
    monkeypatch.setattr(eng.solver, "solve", lambda *a: (calls.append("stage2"), stage2)[1])
    refined = {"method": "traj_opt"}
    monkeypatch.setattr(traj_opt, "optimize", lambda e, p, q: (calls.append("stage3"), (q, refined, {}))[1])
    q, info, timing = eng.solve({"frames": {}, "terrain": None, "q_init": q2[0]})
    assert calls == ["stage2", "stage3"] and info["refine"]["method"] == "traj_opt" and q.shape == q2.shape


@_needs("unitree_g1")
def test_direct_window_kernels_keep_at_most_direct_max_compiled(monkeypatch, engines):
    """The whole-window kernels are compiled per window length and kept in an LRU cache of ``direct_max_compiled``
    sets (at least 2, a solve may need two lengths): a new length drops the least recently used one, a used one
    is kept; the per-frame chunk kernels do not depend on the length."""
    import dataclasses

    from emr.tasks.parkour import _direct_kernels
    from emr.tasks.parkour.fast_opt import DirectParkourOptimizer

    built = []

    def fake(ctx, tb):
        built.append(tb)
        return {"tb": tb}

    monkeypatch.setattr(_direct_kernels, "make_window_kernels", fake)
    eng = engines("unitree_g1")
    spec = dataclasses.replace(eng.config.traj_opt, direct_max_compiled=3)
    opt = DirectParkourOptimizer(eng, spec)
    for tb in (256, 320, 384):
        assert opt._get_window_kernels(tb) == {"tb": tb}
    assert sorted(opt._win_kernels) == [256, 320, 384]
    assert opt._get_window_kernels(256)["tb"] == 256 and built == [256, 320, 384]  # kept: not rebuilt
    opt._get_window_kernels(448)  # drops 320, the least recently used
    assert sorted(opt._win_kernels) == [256, 384, 448]
    opt._get_window_kernels(320)
    assert sorted(opt._win_kernels) == [256, 320, 448] and built == [256, 320, 384, 448, 320]
    tiny = DirectParkourOptimizer(eng, dataclasses.replace(spec, direct_max_compiled=1))
    for tb in (256, 320, 384):
        tiny._get_window_kernels(tb)
    assert len(tiny._win_kernels) == 2
