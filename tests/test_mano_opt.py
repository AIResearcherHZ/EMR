"""tasks.mano_opt: kinematics, bounds, the clip solve, episodes and the command line (on a MANO stand-in)."""

from __future__ import annotations

import importlib.util
import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import trimesh

from emr.datasets.bodies import RigidBody
from emr.datasets.grab import MIRROR_X, GrabEpisode, mirror_mesh, mirror_poses
from emr.human.mano import MANO_FINGER_ORDER, MANO_TIP_VERTEX_IDS, ManoAdapter, load_mano_numpy
from emr.human.regions import FINGERS, TIP_KEYPOINTS
from emr.human.synthetic import build_hand
from emr.paths import REPO_ROOT
from emr.tasks.mano_opt import (
    ManoOptimizer,
    ManoOptResult,
    ManoOptSettings,
    evaluate_mano_opt,
    load_generic,
    mirrored_form,
    optimize_episode,
    optimize_mano,
    own_side,
)

T, PALM_Z = 40, -0.016


def write_mano_files(folder: Path) -> Path:
    """``MANO_RIGHT.pkl`` / ``MANO_LEFT.pkl`` of the synthetic hand: MANO's joint tree, tip ids and blend shapes."""
    hand = build_hand()
    joint = np.zeros(16, int)
    for k, finger in enumerate(FINGERS):
        base = 1 + 3 * MANO_FINGER_ORDER.index(finger)
        joint[base : base + 3] = 1 + 3 * k + np.arange(3)
    _, keypoints = hand.pose(np.zeros((5, 4)))
    order = np.arange(hand.num_vertices)
    for want, tip in zip(MANO_TIP_VERTEX_IDS, keypoints[list(TIP_KEYPOINTS)], strict=True):
        have = int(np.argmin(np.linalg.norm(hand.rest_vertices[order] - tip, axis=1)))
        order[[want, have]] = order[[have, want]]
    v, rank = hand.rest_vertices[order], np.argsort(order)
    joints = hand.bone_transforms(np.zeros((5, 4)))[joint, :3, 3]
    ones = np.c_[v, np.ones(len(v))]
    raw = {
        "v_template": v,
        "J_regressor": (np.linalg.pinv(ones.T) @ np.c_[joints, np.ones(16)].T).T,
        "weights": hand.skin_weights[order][:, joint],
        "shapedirs": np.stack([v * 0.05 * (k == 0) for k in range(10)], -1),
        "posedirs": 1e-3 * np.sin(np.arange(v.size * 135).reshape(*v.shape, 135) * 0.1),
        "kintree_table": np.array([[-1] + [0 if s == 0 else 3 * f + s for f in range(5) for s in range(3)], range(16)]),
        "f": rank[hand.faces],
        "hands_mean": np.full(45, 0.05),
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "MANO_RIGHT.pkl").write_bytes(pickle.dumps(raw))
    flip = np.array([-1.0, 1.0, 1.0])
    rotation_sign = np.tile(np.outer(flip, flip).reshape(-1), 15)
    left = {
        "v_template": v @ MIRROR_X,
        "shapedirs": raw["shapedirs"] * flip[:, None],
        "posedirs": raw["posedirs"] * flip[:, None] * rotation_sign,
        "f": raw["f"][:, ::-1],
    }
    (folder / "MANO_LEFT.pkl").write_bytes(pickle.dumps({**raw, **left}))
    return folder


@pytest.fixture(scope="module")
def mano_dir(tmp_path_factory) -> Path:
    return write_mano_files(tmp_path_factory.mktemp("mano"))


@pytest.fixture(scope="module")
def cache(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("cache")


@pytest.fixture(scope="module")
def adapter(mano_dir) -> ManoAdapter:
    return ManoAdapter(mano_dir, flat_hand_mean=True)


@pytest.fixture(scope="module")
def optimizer() -> ManoOptimizer:
    return ManoOptimizer()


def motion(frames: int = T) -> dict[str, np.ndarray]:
    """A hand that travels, tilts and curls its fingers a little."""
    s = np.linspace(0.0, 2.0 * np.pi, frames)[:, None]
    curl = np.zeros((frames, 15, 3))
    curl[:, :12, 1] = 0.05 * np.sin(s)
    return {
        "global_orient": np.c_[0.1 * np.sin(s), 0.1 * np.cos(s), 0.0 * s],
        "hand_pose": curl.reshape(frames, 45),
        "transl": np.c_[0.05 * np.sin(s), 0.03 * s, 0.4 + 0.0 * s],
    }


def held_box(adapter: ManoAdapter, inputs: dict[str, np.ndarray], depth_m: float = 0.005) -> RigidBody:
    """A box pressed ``depth_m`` (varying by 1 mm) into the palm, moving with the hand."""
    from emr.geometry import so3

    frames = len(inputs["transl"])
    R = so3.rodrigues(inputs["global_orient"])
    wrist = adapter.model.J_regressor[0] @ adapter.model.v_template
    top = PALM_Z + depth_m + 0.001 * np.sin(np.linspace(0, 6, frames))
    center = np.c_[np.full(frames, 0.07), np.zeros(frames), top - 0.02]
    poses = np.tile(np.eye(4), (frames, 1, 1))
    poses[:, :3, :3] = R
    poses[:, :3, 3] = np.einsum("tij,tj->ti", R, center - wrist) + wrist + inputs["transl"]
    return RigidBody("box", trimesh.creation.box(extents=(0.08, 0.05, 0.04)), poses)


def make_episode(adapter: ManoAdapter, bodies: list[RigidBody], inputs: dict[str, np.ndarray], **meta) -> GrabEpisode:
    return GrabEpisode(
        hand=adapter.sequence(inputs["global_orient"], inputs["hand_pose"], transl=inputs["transl"]),
        object_mesh=bodies[0].mesh,
        object_poses=bodies[0].poses,
        meta={"mirrored": None, **meta},
        mano_inputs={"adapter": adapter, **inputs},
        object_bodies=tuple(bodies) if len(bodies) > 1 else None,
    )


@pytest.fixture(scope="module")
def solved(adapter, optimizer, cache):
    """The held box: ``(episode, corrected episode, result)``."""
    inputs = motion()
    episode = make_episode(adapter, [held_box(adapter, inputs)], inputs)
    [(fixed, result)] = optimize_episode(episode, optimizer=optimizer, cache_dir=cache)
    return episode, fixed, result


def test_settings_and_result_round_trip(tmp_path, solved):
    settings = ManoOptSettings(iterations=3)
    assert ManoOptSettings(**settings.to_dict()) == settings
    with pytest.raises(AttributeError):
        settings.iterations = 4
    *_, result = solved
    path = result.save(tmp_path / "clip.npz")
    with np.load(path, allow_pickle=False) as z:
        assert {k: z[k].dtype.kind for k in z.files}["report"] == "U" and all(z[k].dtype != object for k in z.files)
    loaded = ManoOptResult.load(path)
    np.testing.assert_array_equal(loaded.hand_pose, result.hand_pose)
    assert (loaded.side, loaded.mirrored, loaded.report) == ("right", False, result.report)
    assert loaded.num_frames == T and [p.name for p in tmp_path.iterdir()] == ["clip.npz"]


def test_kinematics_match_mano_and_their_jacobian_is_exact(adapter):
    import jax
    import jax.numpy as jnp

    from emr.geometry import so3
    from emr.tasks.mano_opt import kinematics as kin

    rng = np.random.default_rng(0)
    model = kin.hand_model(adapter.model)
    double = jax.tree.map(lambda x: jnp.asarray(x, jnp.float64 if x.dtype.kind == "f" else None), model)
    rotvec, t0, delta = rng.normal(0, 0.4, (16, 3)), rng.normal(0, 0.2, 3), rng.normal(0, 0.05, kin.NUM_DOF)
    R0 = so3.rodrigues(rotvec)

    def surface(d):
        posed = kin.pose(double, R0, t0, d)
        return kin.at_points(double, kin.skin(double, posed, kin.rest_points(double, posed.R)))

    x = np.asarray(surface(jnp.zeros(kin.NUM_DOF)))
    verts, _ = adapter.forward(rotvec[None, 0], rotvec[1:].reshape(1, 45), transl=t0[None])
    np.testing.assert_allclose(x[: verts.shape[1]], verts[0], atol=1e-6)

    idx, g = rng.integers(0, verts.shape[1], 40), rng.normal(size=(40, 3))
    posed = kin.pose(double, R0, t0, delta)
    rows = kin.point_rows(double, posed, kin.rest_points(double, posed.R), jnp.asarray(idx), jnp.asarray(g))
    exact = np.einsum("mi,mij->mj", g, np.asarray(jax.jacfwd(surface)(jnp.asarray(delta)))[idx])
    np.testing.assert_allclose(np.asarray(rows), exact, atol=1e-7 * np.abs(exact).max())


@pytest.mark.parametrize("frames", (1, 2, 3, 7))
def test_coupled_solve_is_the_dense_one(frames):
    from emr.tasks.mano_opt.smoothing import solve_smooth

    rng = np.random.default_rng(1)
    n, lam = 4, 3.0
    M = rng.normal(size=(frames, n, n))
    A, rhs, W2 = M @ M.swapaxes(1, 2) + np.eye(n), rng.normal(size=(frames, n)), rng.uniform(0.5, 2, n)
    D = np.diff(np.eye(frames), 2, axis=0)
    dense = np.kron(D.T @ D, np.diag(lam * W2))
    for t in range(frames):
        dense[t * n : (t + 1) * n, t * n : (t + 1) * n] += A[t]
    want = np.linalg.solve(dense, rhs.reshape(-1)).reshape(frames, n)
    np.testing.assert_allclose(solve_smooth(A, rhs, W2, lam), want, atol=1e-9)


def test_volume_of_known_overlaps():
    from emr.eval.metrics import penetration_volume_per_frame
    from emr.geometry.mesh import closed_mesh

    box = trimesh.creation.box((1.0, 1.0, 1.0))
    still = np.eye(4)[None]
    shifted = (box.vertices + [0.5, 0.2, 0.0])[None]
    open_box = trimesh.Trimesh(box.vertices, box.faces[2:], process=False)
    assert not open_box.is_watertight and closed_mesh(open_box).is_watertight
    for faces, bodies in (
        (box.faces, [RigidBody("a", box, still)]),
        (box.faces[:-2], [RigidBody("a", open_box, still)]),
        (box.faces, [RigidBody("a", box, still), RigidBody("b", box, still)]),
    ):
        np.testing.assert_allclose(penetration_volume_per_frame(shifted, faces, bodies), [0.4], atol=1e-6)
    np.testing.assert_allclose(
        penetration_volume_per_frame(shifted + 5.0, box.faces, [RigidBody("a", box, still)]), [0.0]
    )


def test_distance_gradient_is_the_derivative_of_the_distance():
    import jax
    import jax.numpy as jnp

    from emr.geometry import so3
    from emr.tasks.mano_opt import bounds

    rng = np.random.default_rng(0)
    shape = (7, 6, 5)
    grids = tuple(
        bounds.Grid(jnp.asarray(rng.normal(size=210)), jnp.asarray(shape, float), jnp.asarray(o), 0.01)
        for o in ([-0.03, -0.025, -0.02], [-0.02, -0.03, -0.01])
    )
    Ro = so3.rodrigues(rng.normal(size=(2, 3)))
    frame = bounds.Frame(None, None, jnp.asarray(Ro), jnp.asarray(rng.normal(size=(2, 3)) * 0.005))
    x = jnp.asarray(rng.uniform(-0.04, 0.04, (200, 3)))  # some of them outside the grids
    expected = jax.grad(lambda p: bounds.signed_distance_mm(grids, frame, p).sum())(x)
    assert np.abs(expected).max() > 1.0 and (np.abs(expected).max(1) == 0.0).any()
    np.testing.assert_allclose(bounds.distance_gradient(grids, frame, x), expected, rtol=1e-9, atol=1e-6)


def test_open_cup_keeps_inserted_fingers_and_expels_pierced_ones(cache):
    from emr.tasks.mano_opt.scene import grid_distance, object_scene

    wall = trimesh.creation.annulus(r_min=0.036, r_max=0.040, height=0.10)
    floor = trimesh.creation.cylinder(radius=0.040, height=0.004)
    floor.apply_translation([0.0, 0.0, -0.05])
    mesh = trimesh.boolean.union([wall, floor], engine="manifold")
    finger = trimesh.creation.capsule(height=0.04, radius=0.008, count=[24, 24])
    turned = np.asarray(finger.vertices)[:, [2, 0, 1]]
    pierced = turned - [turned[:, 0].min() - 0.030, 0.0, 0.0]  # from outside, the tip 6 mm past the inner wall
    inserted = np.asarray(finger.vertices) + [0.0, 0.0, 0.03]  # through the opening, in the middle

    def depths(fingers):
        cup = RigidBody("cup", mesh, np.tile(np.eye(4), (len(fingers), 1, 1)))
        return grid_distance(object_scene([cup], fingers, 30.0, cache), fingers).min(1)

    assert depths(pierced[None])[0] < -0.008 and depths(inserted[None])[0] > 0.0
    d = depths(np.stack([inserted] * 5 + [pierced] * 75))  # the same place, later: a finger through the wall again
    assert d[:5].min() > 0.0 and d[40:].max() < -0.008


def test_solve_removes_penetration_and_keeps_contact_and_motion(solved, cache):
    episode, fixed, result = solved
    assert np.median(result.depth_before_mm) > 4.0 and result.depth_after_mm.max() < 1.5
    metrics = evaluate_mano_opt(episode, fixed, cache_dir=cache)
    assert metrics["pen_max_mm"]["after"]["max"] < 1.5 < metrics["pen_max_mm"]["before"]["median"]
    assert metrics["pen_vol_cm3"]["after"]["median"] < 0.3 * metrics["pen_vol_cm3"]["before"]["median"]
    assert metrics["contact_retention_pct"] > 60.0 and metrics["region_retention_pct"] > 85.0
    assert metrics["v2v_mm"] < 8.0 and metrics["accel_rms"]["after"] < 1.2 * metrics["accel_rms"]["before"]
    assert result.report["solve_fps"] > 0 and {"compile_s", "solve_s", "sdf_s", "settings"} <= set(result.report)
    unchanged = evaluate_mano_opt(episode, episode, cache_dir=cache)
    assert unchanged["contact_retention_pct"] == 100.0 and unchanged["v2v_mm"] == 0.0


def test_a_hand_away_from_the_object_does_not_move(adapter, optimizer, cache):
    inputs = motion()
    box = held_box(adapter, inputs, depth_m=-0.05)
    result = optimize_mano({"adapter": adapter, **inputs}, [box], optimizer=optimizer, cache_dir=cache)
    np.testing.assert_allclose(result.transl, inputs["transl"], atol=1e-6)
    moved = adapter.forward(**_forward(vars(result)))[0] - adapter.forward(**_forward(inputs))[0]
    assert np.linalg.norm(moved, axis=-1).max() < 5e-4  # its fingers touch: the soft bounds never quite vanish


def test_no_frame_ends_deeper_than_it_came(adapter, cache):
    inputs = motion()
    box = held_box(adapter, inputs)
    slabs = [box, replace(box, name="lid", poses=box.poses @ trimesh.transformations.translation_matrix([0, 0, 0.065]))]
    settings = ManoOptSettings(iterations=3)  # squeezed from both sides: no pose is free
    result = optimize_mano({"adapter": adapter, **inputs}, slabs, settings=settings, cache_dir=cache)
    limit = np.maximum(result.depth_before_mm, settings.tolerance_mm + settings.slack_mm)
    assert np.all(result.depth_after_mm <= limit + 1e-3) and result.depth_before_mm.max() > 5.0


def test_optimizer_compiles_once(adapter, optimizer, solved, cache):
    inputs = motion(frames=97)
    box = held_box(adapter, inputs)
    optimize_mano({"adapter": adapter, **inputs}, [box], optimizer=optimizer, cache_dir=cache)
    sizes = {k: p._cache_size() for k, p in optimizer._programs.items()}
    result = optimize_mano(
        {"adapter": adapter, **motion(23)}, [box.select(range(23))], optimizer=optimizer, cache_dir=cache
    )
    assert {k: p._cache_size() for k, p in optimizer._programs.items()} == sizes
    assert result.num_frames == 23 and result.report["compile_s"] < 0.05


def test_two_hands_on_an_articulated_object(adapter, optimizer, cache):
    inputs = motion()
    box = held_box(adapter, inputs)
    half = trimesh.creation.box(extents=(0.04, 0.05, 0.04))
    shift = trimesh.transformations.translation_matrix
    hinge = np.stack([trimesh.transformations.rotation_matrix(a, [0, 1, 0]) for a in np.linspace(0, 0.1, T)])
    bodies = [
        RigidBody("bottom", half, box.poses @ shift([-0.02, 0, 0])),
        RigidBody("top", half, box.poses @ shift([0.02, 0, 0]) @ hinge),
    ]
    right = make_episode(adapter, bodies, inputs)
    left_bodies = [RigidBody(b.name, mirror_mesh(b.mesh), mirror_poses(b.poses)) for b in bodies]
    clear = {**inputs, "transl": inputs["transl"] @ MIRROR_X + [0.0, 0.12, 0.0]}  # beside the right hand
    left = make_episode(adapter, left_bodies, clear, mirrored="x")
    pair = optimize_episode(right, left, optimizer=optimizer, cache_dir=cache)
    assert [r.side for _, r in pair] == ["right", "left"] and [r.mirrored for _, r in pair] == [False, True]
    assert pair[0][1].report["solve_s"] == pair[1][1].report["solve_s"]
    assert np.median(pair[0][1].depth_before_mm) > 4.0 and np.median(pair[0][1].depth_after_mm) < 1.3
    with pytest.raises(ValueError, match="same number of frames"):
        optimize_episode(right, left.select_frames(slice(10)), optimizer=optimizer, cache_dir=cache)


def write_generic(folder: Path, adapter: ManoAdapter, **extra) -> tuple[Path, Path, Path]:
    inputs = motion()
    box = held_box(adapter, inputs)
    mesh, poses, hand = folder / "box.obj", folder / "poses.npy", folder / "hand.npz"
    box.mesh.export(mesh)
    np.save(poses, box.poses)
    np.savez(hand, **inputs, fps=25.0, **extra)
    return hand, mesh, poses


def test_generic_files_of_both_sides(tmp_path, adapter, mano_dir):
    hand, mesh, poses = write_generic(tmp_path, adapter)
    right = load_generic(hand, [mesh], [poses], mano_dir=mano_dir)
    np.testing.assert_allclose(right.hand.vertices, adapter.forward(**_forward(motion()))[0], atol=1e-6)
    assert right.hand.fps == 25.0 and right.meta["mirrored"] is None

    left = load_generic(hand, [mesh], [poses], side="left", mano_dir=mano_dir)
    layer = load_mano_numpy(mano_dir / "MANO_LEFT.pkl", flat_hand_mean=True, dtype=np.float64)
    want = layer(betas=np.zeros((1, 10)), **_forward(motion())).vertices
    np.testing.assert_allclose(left.hand.vertices @ MIRROR_X, want, atol=1e-6)
    np.testing.assert_allclose(left.object_poses, mirror_poses(np.load(poses)))

    inputs = left.mano_inputs
    result = ManoOptResult(
        inputs["global_orient"], inputs["hand_pose"], inputs["transl"], np.asarray(inputs["adapter"].model.v_template),
        np.zeros(T), np.zeros(T), side="left", mirrored=True,
    )  # fmt: skip
    own = own_side(result, mano_dir)
    for key, value in motion().items():
        np.testing.assert_allclose(getattr(own, key), value, atol=1e-6)
    np.testing.assert_allclose(mirrored_form(own, mano_dir).transl, result.transl, atol=1e-9)

    np.savez(hand, **motion(), betas=np.eye(10)[0], flat_hand_mean=False)
    shaped = load_generic(hand, [mesh], mano_dir=mano_dir)
    np.testing.assert_allclose(shaped.mano_inputs["hand_pose"], motion()["hand_pose"] + 0.05, atol=1e-7)
    np.testing.assert_allclose(
        shaped.mano_inputs["adapter"].model.v_template, 1.05 * adapter.model.v_template, atol=1e-6
    )
    np.testing.assert_array_equal(shaped.object_poses, np.tile(np.eye(4), (T, 1, 1)))
    with pytest.raises(ValueError, match="pose files"):
        load_generic(hand, [mesh, mesh], [poses], mano_dir=mano_dir)
    np.save(poses, np.eye(4)[None])
    with pytest.raises(ValueError, match="object poses must be"):
        load_generic(hand, [mesh], [poses], mano_dir=mano_dir)


def _forward(inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: inputs[k] for k in ("global_orient", "hand_pose", "transl")}


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("emr_test_mano_cli", REPO_ROOT / "scripts" / "optimize" / "mano.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_generic_round_trip_and_resume(tmp_path, monkeypatch, adapter, mano_dir, cache, cli, capsys):
    monkeypatch.setattr("emr.eval.grab_bench.default_cache_dir", lambda: cache)
    hand, mesh, poses = write_generic(tmp_path, adapter)
    out = tmp_path / "run" / "cup.npz"
    base = ["--mano-npz", hand, "--object-mesh", mesh, "--object-poses", poses, "--mano-dir", mano_dir, "--out", out]
    base = [str(x) for x in base]

    assert cli.main(base) == 0
    result, first = ManoOptResult.load(out), out.stat().st_mtime_ns
    assert np.median(result.depth_before_mm) > 4.0 > 1.3 >= np.median(result.depth_after_mm)
    assert result.report["clip"]["sequence"] == "hand" and "metrics" not in result.report
    assert str(tmp_path) not in json.dumps(result.report)

    assert cli.main(base) == 0
    assert out.stat().st_mtime_ns == first  # finished: skipped
    assert cli.main([*base, "--eval"]) == 0
    scored = ManoOptResult.load(out)
    assert scored.report["metrics"]["v2v_mm"] > 0.0 and scored.report["solve_s"] == result.report["solve_s"]
    assert "palmar contacts kept" in capsys.readouterr().out

    out.write_bytes(out.read_bytes()[:200])  # a broken file is solved again
    assert cli.main(base) == 0
    np.testing.assert_allclose(ManoOptResult.load(out).transl, result.transl)
    assert cli.main([*base, "--set", "iterations=2"]) == 0  # so is a result of other settings
    changed = ManoOptResult.load(out)
    assert changed.report["settings"]["iterations"] == 2
    stamp = out.stat().st_mtime_ns
    assert cli.main([*base, "--set", "iterations=2", "--overwrite"]) == 0
    assert out.stat().st_mtime_ns > stamp


def test_cli_dataset_run_reports_failures(tmp_path, monkeypatch, adapter, cache, cli, capsys):
    monkeypatch.setattr("emr.eval.grab_bench.default_cache_dir", lambda: cache)

    def load(dataset, clip, sides, **options):
        if clip == "s1/broken.npz":
            raise ValueError("no hand")
        inputs = motion()
        return [make_episode(adapter, [held_box(adapter, inputs)], inputs, dataset=dataset, sequence=clip)]

    monkeypatch.setattr("emr.tasks.mano_opt.clips.load_clip", load)
    argv = ["--dataset", "grab", "--clips", "s1/a.npz", "s1/broken.npz", "s1/c.npz", "--limit", "2"]
    assert cli.main([*argv, "--out-dir", str(tmp_path)]) == 1
    summary = json.loads((tmp_path / "grab" / "summary.json").read_text(encoding="utf-8"))
    assert list(summary["clips"]) == ["s1/a.npz"] and "no hand" in summary["errors"]["s1/broken.npz"]
    assert summary["total"]["frames"] == T and (tmp_path / "grab" / "s1_a.npz").is_file()
    assert "1 clips failed" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    (
        [],
        ["--dataset", "grab", "--mano-npz", "x.npz"],
        ["--mano-npz", "x.npz", "--out", "y.npz"],
        ["--dataset", "grab", "--set", "nope=1"],
    ),
)
def test_cli_rejects_incomplete_calls(cli, argv):
    with pytest.raises(SystemExit):
        cli.parse_args(argv)


def _real_data(dataset: str) -> bool:
    from emr.human.mano import resolve_mano_path

    try:
        resolve_mano_path(None)
        if dataset == "grab":
            from emr.datasets.grab import resolve_grab_root

            return (resolve_grab_root(None) / "s1" / "mug_pass_1.npz").is_file()
        from emr.datasets.arctic import resolve_arctic_root

        return (resolve_arctic_root(None) / "raw_seqs" / "s01" / "ketchup_use_01.mano.npy").is_file()
    except FileNotFoundError:
        return False


def _best_fps(optimizer: ManoOptimizer, episodes: list, repeats: int = 5) -> float:
    return max(optimize_episode(*episodes, optimizer=optimizer)[0][1].report["solve_fps"] for _ in range(repeats))


@pytest.mark.skipif(not _real_data("grab"), reason="needs GRAB s1 and MANO")
def test_grab_mug_thumb_leaves_the_wall():
    from emr.tasks.mano_opt import load_clip

    optimizer, [episode] = ManoOptimizer(), load_clip("grab", "s1/mug_pass_1.npz")
    [(fixed, _)] = optimize_episode(episode, optimizer=optimizer)
    metrics = evaluate_mano_opt(episode, fixed)
    assert metrics["pen_max_mm"]["before"]["median"] > 5.0 and metrics["pen_max_mm"]["after"]["median"] < 1.3
    assert metrics["pen_max_mm"]["after"]["max"] < 2.5
    assert metrics["pen_vol_cm3"]["after"]["median"] < 0.1 * metrics["pen_vol_cm3"]["before"]["median"]
    assert metrics["region_retention_pct"] > 90.0 and metrics["v2v_mm"] < 4.0
    assert metrics["accel_rms"]["after"] < 1.05 * metrics["accel_rms"]["before"]
    assert _best_fps(optimizer, [episode]) >= 200.0


@pytest.mark.skipif(not _real_data("arctic"), reason="needs ARCTIC s01 and MANO")
def test_arctic_two_hands_on_an_articulated_object():
    from emr.tasks.mano_opt import load_clip

    optimizer, episodes = ManoOptimizer(), load_clip("arctic", "s01/ketchup_use_01", ("right", "left"))
    assert len(episodes[0].object_bodies) == 2
    for episode, (fixed, result) in zip(episodes, optimize_episode(*episodes, optimizer=optimizer), strict=True):
        assert np.quantile(result.depth_after_mm, 0.95) < 1.6 < np.quantile(result.depth_before_mm, 0.95)
        before, after = (np.diff(e.hand.keypoints, 2, axis=0) for e in (episode, fixed))
        assert np.sqrt((after**2).mean()) < 1.05 * np.sqrt((before**2).mean())
    assert _best_fps(optimizer, episodes, repeats=3) >= 200.0
