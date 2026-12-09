"""Tests for the GRAB loader (extreme_motion_retargeting.datasets.grab) and the GRAB bench
(extreme_motion_retargeting.eval.grab_bench).

Unit tests write tiny GRAB-format sequences (nested dicts pickled into ``.npz``, as in the
official release) to ``tmp_path`` and use a MANO-like stand-in built from the synthetic hand,
so they need neither the dataset nor the MANO model. The real-data tests run only when
``$EMR_GRAB_DIR`` and ``$EMR_MANO_DIR`` are set; they pin the conventions the loader
relies on (object rotation, ``flat_hand_mean``, fullpose vs. PCA).
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

import extreme_motion_retargeting.datasets.grab as grab
from extreme_motion_retargeting.contact import ContactAnchors
from extreme_motion_retargeting.datasets.grab import (
    GRAB_DIR_ENV,
    GrabEpisode,
    SelectionRule,
    build_manifest,
    contact_window,
    list_sequences,
    load_grab_sequence,
    object_poses_from_params,
    read_manifest,
    relative_sequence_path,
    resample_indices,
    resolve_grab_root,
    select_clips,
    sequence_stats,
    write_manifest,
)
from extreme_motion_retargeting.eval.bench import cut_clip
from extreme_motion_retargeting.eval.grab_bench import GRAB_MODE, clip_label, make_grab_clip
from extreme_motion_retargeting.eval.metrics import AnchorFrameRecords, ClipMetrics, aggregate
from extreme_motion_retargeting.human.mano import MANO_DIR_ENV, MANO_FINGER_ORDER, ManoAdapter
from extreme_motion_retargeting.human.regions import FINGERS, TIP_KEYPOINTS
from extreme_motion_retargeting.human.synthetic import build_hand
from extreme_motion_retargeting.paths import check_relative

T_SRC = 48  # source frames at 120 fps
OBJ = "ball"
INDEX_TIP_KEYPOINT = TIP_KEYPOINTS[FINGERS.index("index")]


# ----------------------------------------------------------------------------------------
# MANO-like stand-in and synthetic GRAB files
# ----------------------------------------------------------------------------------------


class RigidMano:
    """MANO-like model from the synthetic hand: rigid global pose, hand_pose ignored."""

    def __init__(self, v_template: np.ndarray | None = None, pose_mean: np.ndarray | None = None) -> None:
        hand = build_hand()
        self.hand = hand
        self.faces = hand.faces
        self.v_template = hand.rest_vertices if v_template is None else np.asarray(v_template, dtype=np.float64)
        perm = np.zeros(16, dtype=np.int64)
        for k, finger in enumerate(FINGERS):
            base = 1 + 3 * MANO_FINGER_ORDER.index(finger)
            perm[base : base + 3] = 1 + 3 * k + np.arange(3)
        self.lbs_weights = torch.as_tensor(hand.skin_weights[:, perm])
        self.joints = hand.bone_transforms(np.zeros((5, 4)))[perm, :3, 3]
        self.pose_mean = torch.zeros(48) if pose_mean is None else torch.as_tensor(pose_mean)
        self.num_betas = 10
        _, kp = hand.pose(np.zeros((5, 4)))
        dist = np.linalg.norm(hand.rest_vertices[:, None] - kp[list(TIP_KEYPOINTS)], axis=-1)
        self.tip_vertex_ids = tuple(np.argmin(dist, axis=0).tolist())
        self.rest_keypoints = kp

    def __call__(self, betas, global_orient, hand_pose, transl) -> SimpleNamespace:
        rot = Rotation.from_rotvec(global_orient.double().numpy()).as_matrix()
        tr = transl.double().numpy()[:, None]
        return SimpleNamespace(
            vertices=torch.as_tensor(self.v_template @ np.swapaxes(rot, 1, 2) + tr),
            joints=torch.as_tensor(self.joints @ np.swapaxes(rot, 1, 2) + tr),
        )


def rigid_adapter(v_template: np.ndarray | None = None) -> ManoAdapter:
    model = RigidMano(v_template)
    return ManoAdapter(model=model, tip_vertex_ids=model.tip_vertex_ids)


@pytest.fixture(scope="module")
def adapter() -> ManoAdapter:
    return rigid_adapter()


def _ball() -> trimesh.Trimesh:
    return trimesh.creation.icosphere(subdivisions=2, radius=0.012)


def write_sequence(root: Path, subject: str, name: str, *, obj: str = OBJ, contact: tuple[int, int] = (12, 30),
                   part_id: int = 42, seed: int = 0) -> str:
    """A GRAB-format sequence: hand at rest moving slowly, ball on the index fingertip."""
    rng = np.random.default_rng(seed)
    mesh_dir = root / "tools" / "object_meshes" / "contact_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    ball = _ball()
    if not (mesh_dir / f"{obj}.ply").is_file():
        ball.export(mesh_dir / f"{obj}.ply")
    if not (mesh_dir / "table.ply").is_file():
        trimesh.creation.box((0.5, 0.01, 0.5)).export(mesh_dir / "table.ply")
    t = np.arange(T_SRC)
    hand_go = np.zeros((T_SRC, 3))
    hand_go[:, 2] = 0.002 * t
    hand_tr = np.stack([0.001 * t, np.zeros(T_SRC), np.full(T_SRC, 0.8)], axis=1)
    # Ball centred on the index tip keypoint of the rigidly posed rest hand.
    kp = RigidMano().rest_keypoints[INDEX_TIP_KEYPOINT]
    rot_h = Rotation.from_rotvec(hand_go).as_matrix()
    centre = np.einsum("tij,j->ti", rot_h, kp) + hand_tr
    obj_go = rng.normal(scale=0.8, size=(T_SRC, 3))
    labels = np.zeros((T_SRC, len(ball.vertices)), dtype=np.int8)
    labels[contact[0] : contact[1], :20] = part_id
    labels[:, 30:35] = 16  # head contact: not the right hand
    params = lambda go, tr: {"global_orient": go, "transl": tr}  # noqa: E731
    seq = {
        "gender": np.asarray("male"), "sbj_id": np.asarray(subject), "framerate": np.asarray(120.0),
        "obj_name": np.asarray(obj), "motion_intent": np.asarray(name.split("_")[1] if "_" in name else "lift"),
        "n_comps": np.asarray(24), "n_frames": np.asarray(T_SRC),
        "rhand": {"params": {**params(hand_go.astype(np.float32), hand_tr.astype(np.float32)),
                             "hand_pose": np.zeros((T_SRC, 24), np.float32),
                             "fullpose": np.zeros((T_SRC, 45), np.float32)},
                  "vtemp": f"tools/subject_meshes/male/{subject}_rhand.ply"},
        "object": {"params": params(obj_go, centre), "object_mesh": f"tools/object_meshes/contact_meshes/{obj}.ply"},
        "table": {"params": params(np.zeros((T_SRC, 3)), np.tile([0.0, 0.0, 0.7], (T_SRC, 1))),
                  "table_mesh": "tools/object_meshes/contact_meshes/table.ply"},
        "contact": {"body": np.zeros((T_SRC, 4), np.int8), "object": labels, "threshold": 2e-5},
    }
    (root / subject).mkdir(parents=True, exist_ok=True)
    np.savez(root / subject / f"{name}.npz", **seq)  # dicts are stored as pickled object arrays
    return f"{subject}/{name}.npz"


@pytest.fixture()
def grab_root(tmp_path: Path) -> Path:
    write_sequence(tmp_path, "s1", f"{OBJ}_lift")
    return tmp_path


# ----------------------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------------------


def test_root_from_argument_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import extreme_motion_retargeting.paths as paths

    monkeypatch.delenv(GRAB_DIR_ENV, raising=False)
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "no_data")  # no GRAB folder at the default place
    with pytest.raises(FileNotFoundError, match=GRAB_DIR_ENV):
        resolve_grab_root()
    with pytest.raises(FileNotFoundError):
        resolve_grab_root(tmp_path / "missing")
    assert resolve_grab_root(tmp_path) == tmp_path
    monkeypatch.setenv(GRAB_DIR_ENV, str(tmp_path))
    assert resolve_grab_root() == tmp_path


def test_relative_sequence_paths(tmp_path: Path) -> None:
    assert relative_sequence_path("s1/apple_lift", tmp_path) == "s1/apple_lift.npz"
    assert relative_sequence_path("s1/apple_lift.npz", tmp_path) == "s1/apple_lift.npz"
    assert relative_sequence_path(tmp_path / "s2" / "x.npz", tmp_path) == "s2/x.npz"
    with pytest.raises(ValueError):
        relative_sequence_path(tmp_path.parent / "elsewhere.npz", tmp_path)
    with pytest.raises(ValueError):
        relative_sequence_path("../s1/x.npz", tmp_path)


def test_list_sequences(tmp_path: Path) -> None:
    write_sequence(tmp_path, "s2", "ball_pass_1")
    write_sequence(tmp_path, "s1", "ball_lift")
    write_sequence(tmp_path, "s10", "ball_lift")
    assert list_sequences(tmp_path) == ["s1/ball_lift.npz", "s10/ball_lift.npz", "s2/ball_pass_1.npz"]
    assert list_sequences(tmp_path, subjects=["s2"]) == ["s2/ball_pass_1.npz"]


# ----------------------------------------------------------------------------------------
# Conventions and resampling
# ----------------------------------------------------------------------------------------


def test_resample_indices() -> None:
    np.testing.assert_array_equal(resample_indices(10, 120, 30), [0, 4, 8])
    np.testing.assert_array_equal(resample_indices(100, 120, 60, start=5, stop=12), [5, 7, 9, 11])
    np.testing.assert_array_equal(resample_indices(5, 120, 120), np.arange(5))
    with pytest.raises(ValueError):
        resample_indices(100, 120, 50)  # 2.4 is not an integer stride
    with pytest.raises(ValueError):
        resample_indices(100, 120, 240)  # no upsampling
    with pytest.raises(ValueError):
        resample_indices(10, 120, 30, start=10)


def test_object_pose_convention() -> None:
    # GRAB tools/objectmodel.py: v_world = v @ R(global_orient) + transl (row vectors).
    rng = np.random.default_rng(1)
    go, tr = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    v = rng.normal(size=(7, 3))
    poses = object_poses_from_params(go, tr)
    rot = Rotation.from_rotvec(go).as_matrix()
    for t in range(4):
        world = v @ poses[t, :3, :3].T + poses[t, :3, 3]
        np.testing.assert_allclose(world, v @ rot[t] + tr[t], atol=1e-12)
        assert not np.allclose(world, v @ rot[t].T + tr[t])
    np.testing.assert_allclose(poses[:, 3], np.tile([0, 0, 0, 1.0], (4, 1)))


def test_contact_window() -> None:
    frames = np.zeros(50, dtype=bool)
    frames[10:20] = True
    assert contact_window(frames, fps=10, pad_s=0.5) == (5, 25)
    assert contact_window(frames, fps=10, pad_s=2.0) == (0, 40)
    assert contact_window(np.zeros(5, dtype=bool)) is None


# ----------------------------------------------------------------------------------------
# Episodes
# ----------------------------------------------------------------------------------------


def _assert_relative(obj) -> None:
    check_relative(obj, "episode")
    text = json.dumps(obj)
    assert "/home/" not in text and "/tmp" not in text and "\\\\" not in text


def test_load_episode(grab_root: Path, adapter: ManoAdapter) -> None:
    ep = load_grab_sequence("s1/ball_lift", grab_root, mano=adapter, crop="none", fps=30)
    assert isinstance(ep, GrabEpisode)
    idx = np.arange(0, T_SRC, 4)
    assert ep.num_frames == len(idx) and ep.hand.fps == 30.0
    assert ep.object_poses.shape == (len(idx), 4, 4) and ep.object_contact.shape == (len(idx), 162)
    assert len(ep.object_mesh.vertices) == 162  # unprocessed: label columns match vertices
    assert ep.table_mesh is not None and ep.table_poses.shape == (len(idx), 4, 4)
    m = ep.meta
    assert m["sequence"] == "s1/ball_lift.npz" and m["subject"] == "s1" and m["object"] == OBJ
    assert m["intent"] == "lift" and m["source_fps"] == 120.0 and m["fps"] == 30.0 and m["stride"] == 4
    assert m["source_frames"] == idx.tolist() and m["hand_template"] == "mano_mean"
    assert m["object_mesh"] == f"tools/object_meshes/contact_meshes/{OBJ}.ply"
    _assert_relative(m)
    # Hand: rigid pose of the rest template, from the stored (global_orient, transl).
    raw = grab.load_grab_npz(grab_root / "s1/ball_lift.npz")
    p = raw["rhand"]["params"]
    rot = Rotation.from_rotvec(p["global_orient"][idx].astype(np.float64)).as_matrix()
    expected = adapter.model.v_template @ np.swapaxes(rot, 1, 2) + p["transl"][idx, None]
    np.testing.assert_allclose(ep.hand.vertices, expected, atol=1e-5)
    # GRAB labels: only the right-hand part id counts.
    rh = ep.right_hand_object_contact()
    assert rh[:, :20].any() and not rh[:, 20:].any()
    np.testing.assert_array_equal(ep.right_hand_contact_frames(), (idx >= 12) & (idx < 30))
    # The ball sits on the index fingertip in every frame.
    tip = ep.hand.keypoints[:, INDEX_TIP_KEYPOINT]
    centre = np.stack([ep.object_vertices_world(t).mean(axis=0) for t in range(ep.num_frames)])
    np.testing.assert_allclose(centre, tip, atol=1e-4)


def test_env_root_and_contact_crop(grab_root: Path, adapter: ManoAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(GRAB_DIR_ENV, str(grab_root))
    ep = load_grab_sequence("s1/ball_lift.npz", mano=adapter, contact_pad_s=0.05)
    # Contact on source frames [12, 30), padded by 6 frames -> [6, 36), stride 4.
    assert ep.meta["source_frames"] == list(range(6, 36, 4)) and ep.meta["crop"] == "contact"
    ep = load_grab_sequence("s1/ball_lift.npz", mano=adapter, crop="none", fps=60, window=(4, 20))
    assert ep.meta["source_frames"] == list(range(4, 20, 2)) and ep.hand.fps == 60.0


def test_mean_template_warns_once(grab_root: Path, adapter: ManoAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grab, "_WARNED_TEMPLATES", set())
    with pytest.warns(RuntimeWarning, match="mean MANO shape"):
        load_grab_sequence("s1/ball_lift", grab_root, mano=adapter)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_grab_sequence("s1/ball_lift", grab_root, mano=adapter)
    with pytest.raises(FileNotFoundError, match="template"):
        load_grab_sequence("s1/ball_lift", grab_root, mano=adapter, hand_template="subject")


def test_subject_template_factory(grab_root: Path) -> None:
    rest = RigidMano().v_template
    tdir = grab_root / "tools" / "subject_meshes" / "male"
    tdir.mkdir(parents=True)
    scaled = 1.1 * rest
    trimesh.Trimesh(scaled, RigidMano().faces, process=False).export(tdir / "s1_rhand.ply")
    seen = []

    def factory(v_template):
        seen.append(v_template)
        return rigid_adapter(v_template)

    ep = load_grab_sequence("s1/ball_lift", grab_root, mano=factory, crop="none")
    assert ep.meta["hand_template"] == "tools/subject_meshes/male/s1_rhand.ply"
    np.testing.assert_allclose(seen[0], scaled, atol=1e-6)
    ep_mean = load_grab_sequence("s1/ball_lift", grab_root, mano=factory, crop="none", hand_template="mean")
    assert ep_mean.meta["hand_template"] == "mano_mean" and seen[-1] is None


def test_requires_flat_hand_mean(grab_root: Path) -> None:
    model = RigidMano(pose_mean=np.full(48, 0.1))
    bad = ManoAdapter(model=model, tip_vertex_ids=model.tip_vertex_ids)
    with pytest.raises(ValueError, match="flat_hand_mean"):
        load_grab_sequence("s1/ball_lift", grab_root, mano=bad)


def test_mano_adapter_template_arguments(adapter: ManoAdapter) -> None:
    assert adapter.template_name == "mano_mean"
    with pytest.raises(ValueError, match="v_template"):
        ManoAdapter(model=adapter.model, v_template=np.zeros((10, 3)))


class RecordingAdapter(ManoAdapter):
    """Stand-in for extreme_motion_retargeting.human.mano.ManoAdapter in grab._default_adapter (no MANO file)."""

    calls: list[np.ndarray | None] = []

    def __init__(self, model_dir=None, *, flat_hand_mean=False, v_template=None, template_name=None, **_):
        RecordingAdapter.calls.append(None if v_template is None else np.asarray(v_template))
        if v_template is not None and np.asarray(v_template).shape != RigidMano().v_template.shape:
            raise ValueError(f"v_template must be {RigidMano().v_template.shape}, got {np.shape(v_template)}")
        model = RigidMano(v_template)
        super().__init__(model=model, tip_vertex_ids=model.tip_vertex_ids, template_name=template_name)


def test_default_adapter_with_subject_template(grab_root: Path, tmp_path_factory,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    import extreme_motion_retargeting.human.mano as mano_mod

    model_file = tmp_path_factory.mktemp("mano") / "MANO_RIGHT.pkl"
    model_file.write_bytes(b"stand-in")
    monkeypatch.setattr(mano_mod, "ManoAdapter", RecordingAdapter)
    monkeypatch.setattr(mano_mod, "resolve_mano_path", lambda model_dir=None: model_file)
    monkeypatch.setattr(grab, "_ADAPTER_CACHE", {})
    monkeypatch.setattr(RecordingAdapter, "calls", [])
    rel = "tools/subject_meshes/male/s1_rhand.ply"
    tdir = grab_root / "tools" / "subject_meshes" / "male"
    tdir.mkdir(parents=True)
    scaled = 1.1 * RigidMano().v_template
    trimesh.Trimesh(scaled, RigidMano().faces, process=False).export(tdir / "s1_rhand.ply")
    assert grab.resolved_hand_template("s1/ball_lift", grab_root) == rel

    ep = load_grab_sequence("s1/ball_lift", grab_root, crop="none")
    assert ep.meta["hand_template"] == rel and ep.hand.meta["hand_template"] == rel
    assert len(RecordingAdapter.calls) == 1
    np.testing.assert_allclose(RecordingAdapter.calls[0], scaled, atol=1e-6)
    load_grab_sequence("s1/ball_lift", grab_root, crop="none")  # adapter cache hit
    assert len(RecordingAdapter.calls) == 1
    ep_mean = load_grab_sequence("s1/ball_lift", grab_root, crop="none", hand_template="mean")
    assert ep_mean.meta["hand_template"] == "mano_mean" and RecordingAdapter.calls[-1] is None
    assert len(grab._ADAPTER_CACHE) == 2  # one entry per template
    # The scaled template scales the rest hand.
    np.testing.assert_allclose(ep.hand.vertices[0] - ep.hand.vertices[0].mean(0),
                               1.1 * (ep_mean.hand.vertices[0] - ep_mean.hand.vertices[0].mean(0)), atol=1e-6)
    # A malformed template names its GRAB-root-relative path.
    trimesh.Trimesh(scaled[:10], np.array([[0, 1, 2]]), process=False).export(tdir / "s1_rhand.ply")
    monkeypatch.setattr(grab, "_ADAPTER_CACHE", {})
    monkeypatch.setattr(grab, "_MESH_CACHE", {})
    with pytest.raises(ValueError, match=rel):
        load_grab_sequence("s1/ball_lift", grab_root, crop="none")


def test_resolved_hand_template(grab_root: Path) -> None:
    rel = "tools/subject_meshes/male/s1_rhand.ply"
    assert grab.resolved_hand_template("s1/ball_lift", grab_root) == "mano_mean"
    assert grab.resolved_hand_template("s1/ball_lift", grab_root, "mean") == "mano_mean"
    assert grab.resolved_hand_template("s1/ball_lift", grab_root, "subject") is None
    tdir = grab_root / "tools" / "subject_meshes" / "male"
    tdir.mkdir(parents=True)
    trimesh.Trimesh(RigidMano().v_template, RigidMano().faces, process=False).export(tdir / "s1_rhand.ply")
    assert grab.resolved_hand_template("s1/ball_lift.npz", grab_root) == rel
    assert grab.resolved_hand_template("s1/ball_lift", grab_root, "subject") == rel
    assert grab.resolved_hand_template("s1/ball_lift", grab_root, "mean") == "mano_mean"
    with pytest.raises(ValueError, match="hand_template"):
        grab.resolved_hand_template("s1/ball_lift", grab_root, "other")


_mano_only = pytest.mark.skipif(not os.environ.get(MANO_DIR_ENV), reason=f"set ${MANO_DIR_ENV} (MANO_RIGHT.pkl)")


@_mano_only
def test_real_mano_v_template() -> None:
    mean = ManoAdapter(flat_hand_mean=True)
    tmpl = 1.1 * mean.model.v_template.detach().cpu().numpy()
    big = ManoAdapter(flat_hand_mean=True, v_template=tmpl, template_name="x")
    assert big.template_name == "x" and mean.template_name == "mano_mean"
    zero = (np.zeros((1, 3)), np.zeros((1, 45)))
    v_mean, _ = mean.forward(*zero)
    v_big, _ = big.forward(*zero)
    np.testing.assert_allclose(v_big, 1.1 * v_mean, atol=1e-6)
    with pytest.raises(ValueError, match=r"\[778, 3\]"):
        ManoAdapter(flat_hand_mean=True, v_template=np.zeros((10, 3)))


# ----------------------------------------------------------------------------------------
# Bench clips
# ----------------------------------------------------------------------------------------


def test_grab_clip_cut_and_cache(grab_root: Path, adapter: ManoAdapter, tmp_path_factory) -> None:
    cache = tmp_path_factory.mktemp("cache")
    clip = make_grab_clip("s1/ball_lift", grab_root, mano=adapter, crop="none", cache_dir=cache)
    assert clip.mode == GRAB_MODE and clip.name == "s1_ball_lift" == clip_label("s1/ball_lift.npz")
    assert clip.anchors.active.any(), "the fingertip inside the ball must give anchors"
    assert clip.anchors.meta["source_kind"] == "proximity" and not clip.episode.meta["anchor_cache_hit"]
    files = list(cache.glob("*.npz"))
    assert len(files) == 1 and files[0].name.startswith("s1_ball_lift_")
    again = make_grab_clip("s1/ball_lift", grab_root, mano=adapter, crop="none", cache_dir=cache)
    assert again.episode.meta["anchor_cache_hit"]
    np.testing.assert_array_equal(again.anchors.active, clip.anchors.active)
    np.testing.assert_allclose(again.anchors.c, clip.anchors.c)
    # A different setting is a different cache entry.
    other = make_grab_clip("s1/ball_lift", grab_root, mano=adapter, crop="none", cache_dir=cache, threshold=0.002)
    assert not other.episode.meta["anchor_cache_hit"] and len(list(cache.glob("*.npz"))) == 2
    # max_frames cuts after extraction.
    short = make_grab_clip("s1/ball_lift", grab_root, mano=adapter, crop="none", cache_dir=cache, max_frames=5)
    assert short.num_frames == 5 and short.episode.meta["anchor_cache_hit"]
    np.testing.assert_array_equal(short.anchors.active, clip.anchors.active[:5])
    # cut_clip on a GRAB episode.
    idx = [1, 3, 4]
    ep, anc = cut_clip(clip.episode, clip.anchors, idx)
    assert isinstance(ep, GrabEpisode) and ep.num_frames == 3 and anc.num_frames == 3
    assert ep.meta["source_frames"] == [clip.episode.meta["source_frames"][i] for i in idx]
    np.testing.assert_array_equal(ep.object_poses, clip.episode.object_poses[idx])
    np.testing.assert_array_equal(ep.object_contact, clip.episode.object_contact[idx])
    np.testing.assert_array_equal(ep.table_poses, clip.episode.table_poses[idx])
    np.testing.assert_array_equal(ep.hand.vertices, clip.episode.hand.vertices[idx])
    np.testing.assert_array_equal(anc.c, clip.anchors.c[idx])
    ep2, _ = cut_clip(clip.episode, clip.anchors, slice(2, 6))
    assert ep2.meta["source_frames"] == clip.episode.meta["source_frames"][2:6]
    _assert_relative(clip.anchors.meta)


def test_cut_clip_without_anchors_fields(adapter: ManoAdapter, grab_root: Path) -> None:
    ep = load_grab_sequence("s1/ball_lift", grab_root, mano=adapter, crop="none")
    n = ep.num_frames
    anc = ContactAnchors(["index_distal"], np.zeros((n, 1, 3)), np.zeros((n, 1, 3)), np.zeros((n, 1)),
                         np.zeros((n, 1), bool), fps=30.0)
    cut, canc = cut_clip(ep, anc, slice(0, 2))
    assert cut.num_frames == 2 and canc.num_frames == 2 and ep.num_frames == n


# ----------------------------------------------------------------------------------------
# Selection and manifests
# ----------------------------------------------------------------------------------------


def _stats(seq: str, obj: str, contact_s: float) -> dict:
    return {"sequence": seq, "subject": seq.split("/")[0], "object": obj, "rh_contact_s": contact_s}


def test_selection_is_deterministic_and_diverse() -> None:
    stats = [_stats(f"s1/{o}_{i}.npz", o, 2.0) for o in ("apple", "mug", "cup") for i in range(4)]
    stats.append(_stats("s1/knife_1.npz", "knife", 0.5))  # below min_contact_s
    a = select_clips(stats, num_clips=5)
    rng = np.random.default_rng(0)
    b = select_clips([stats[i] for i in rng.permutation(len(stats))], num_clips=5)
    assert a == b and len(a) == 5 and "s1/knife_1.npz" not in a
    objects = [s.split("/")[1].split("_")[0] for s in a]
    assert sorted(objects[:3]) == ["apple", "cup", "mug"]  # one per object first
    assert len(select_clips(stats, 100)) == 12 and "s1/knife_1.npz" in select_clips(stats, 100, min_contact_s=0.0)
    # A new subject only adds candidates: the old order within each object is kept.
    more = stats + [_stats(f"s2/{o}_{i}.npz", o, 2.0) for o in ("apple", "mug") for i in range(2)]
    all_old = select_clips(stats, 100)
    all_new = [s for s in select_clips(more, 100) if s.startswith("s1/")]
    for obj in ("apple", "mug", "cup"):
        assert [s for s in all_new if obj in s] == [s for s in all_old if obj in s]


def test_manifest_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, obj in [("ball_lift", "ball"), ("ball_pass_1", "ball"), ("cube_lift", "cube")]:
        write_sequence(tmp_path, "s1", name, obj=obj)
    write_sequence(tmp_path, "s1", "cube_offhand_1", obj="cube", contact=(0, 0))  # no right-hand contact
    st = sequence_stats("s1/ball_lift", tmp_path)
    assert st["rh_contact_frames"] == 18 and st["rh_contact_s"] == pytest.approx(18 / 120)
    path = tmp_path / "out" / "manifest.json"
    chosen = build_manifest(path, tmp_path, SelectionRule(num_clips=10, min_contact_s=0.1))
    assert sorted(chosen) == ["s1/ball_lift.npz", "s1/ball_pass_1.npz", "s1/cube_lift.npz"]
    assert read_manifest(path) == chosen
    text = path.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    data = json.loads(text)
    assert data["num_eligible"] == 3 and data["num_candidates"] == 4 and data["selection"]["min_contact_s"] == 0.1
    assert all(not Path(s).is_absolute() for s in data["sequences"])
    assert build_manifest(tmp_path / "again.json", tmp_path, SelectionRule(num_clips=10, min_contact_s=0.1)) == chosen
    with pytest.raises(ValueError):
        write_manifest(tmp_path / "bad.json", [str(tmp_path / "s1" / "ball_lift.npz")])


# ----------------------------------------------------------------------------------------
# Metrics round trip (resume)
# ----------------------------------------------------------------------------------------


def _sample_records() -> AnchorFrameRecords:
    n = 3
    return AnchorFrameRecords(
        frame=np.array([0, 1, 1]), pad=np.array([2, 2, 4]), pad_link=["a", "a", "b"],
        regions=[("index_distal",), ("index_distal", "index_middle"), ("palm",)], finger=["index", "index", "palm"],
        force=np.ones(n), inside=np.array([True, False, False]), gap_mm=np.array([0.5, 3.0, 1.0]),
        within_delta=np.array([True, False, True]), nearest_sample=np.arange(n),
        nearest_sample_dist_mm=np.ones(n), nearest_sample_palmar=np.ones(n, bool),
        established=np.array([True, False, True]), established_sentence=np.array([True, False, True]),
        established_grouped=np.array([True, False, True]), cos_normal=np.array([0.9, 0.1, 0.8]),
        in_cone=np.array([True, False, True]), nearest_palmar_pad=np.array([2, 2, 4]),
        nearest_palmar_dist_mm=np.ones(n), correct_region=np.array([True, False, True]),
        correct_pad=np.array([True, False, False]),
    )


def test_clip_metrics_npz_roundtrip(tmp_path: Path) -> None:
    rec = _sample_records()
    m = ClipMetrics(rec, num_frames=2, frame_has_anchor=np.array([True, True]),
                    penetration_mm=np.array([1.0, 2.5]), name="x", meta={"k": 1})
    np.savez(tmp_path / "m.npz", **m.to_npz_dict("metrics_card_"))
    with np.load(tmp_path / "m.npz") as data:
        back = ClipMetrics.from_npz_dict(data, "metrics_card_")
    assert back.summary() == m.summary() and back.records.regions == rec.regions and back.meta == {"k": 1}
    agg_a, agg_b = aggregate([m]), aggregate([back])
    assert {k: v for k, v in agg_a.items() if k != "per_clip"} == {k: v for k, v in agg_b.items() if k != "per_clip"}
    m.penetration_mm = None
    with np.load(_save(tmp_path / "n.npz", m.to_npz_dict())) as data:
        assert ClipMetrics.from_npz_dict(data).penetration_mm is None


def test_grab_clip_penetration_fill(grab_root: Path, adapter: ManoAdapter, tmp_path_factory) -> None:
    from extreme_motion_retargeting.eval.bench import evaluate_clip
    from extreme_motion_retargeting.eval.grab_bench import SOLID_CACHE_SUBDIR

    cache = tmp_path_factory.mktemp("cache")
    # The ball is solid: no cavity, the shell alone scores Eq. 18.
    clip = make_grab_clip("s1/ball_lift", grab_root, mano=adapter, crop="none", cache_dir=cache)
    assert clip.penetration_solid is None and not clip.episode.meta["object_open_cavity"]
    assert clip.episode.meta["penetration_source"] == "mesh" and clip.episode.meta["object_cavity_ratio"] < 0.1
    assert len(list((cache / SOLID_CACHE_SUBDIR).glob("ball_*.npz"))) == 1
    # Forced fill (ratio threshold 0): the filled solid also scores Eq. 18.
    forced = make_grab_clip("s1/ball_lift", grab_root, mano=adapter, crop="none", cache_dir=cache,
                            min_cavity_ratio=0.0)
    assert forced.penetration_solid is not None and forced.episode.meta["object_open_cavity"]
    assert forced.episode.meta["penetration_source"] == "mesh+cavity_fill"
    from extreme_motion_retargeting.robots import RobotHand

    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float32)
    q = np.zeros((forced.num_frames, robot.dof))
    assert evaluate_clip(robot, q, forced).meta["penetration_source"] == "mesh+cavity_fill"
    none = make_grab_clip("s1/ball_lift", grab_root, mano=adapter, crop="none", cache_dir=cache, pen_fill="none",
                          min_cavity_ratio=0.0)
    assert none.penetration_solid is None and none.episode.meta["pen_fill"] == "none"
    with pytest.raises(ValueError, match="pen_fill"):
        make_grab_clip("s1/ball_lift", grab_root, mano=adapter, crop="none", cache_dir=cache, pen_fill="hull")


def test_runner_resume_key_and_template_check(tmp_path: Path) -> None:
    from extreme_motion_retargeting.eval.grab_bench import code_fingerprint, load_clip, path_digest, settings_key

    base = {"version": 3, "pen_fill": "cavity", "grab_root": path_digest(tmp_path / "grab"),
            "mano_model": path_digest(tmp_path / "mano" / "MANO_RIGHT.pkl"), "code": code_fingerprint()}
    assert str(tmp_path) not in json.dumps(base)  # roots are stored as hashes only
    key = settings_key(base)
    variants = [{**base, "grab_root": path_digest(tmp_path / "grab2")},
                {**base, "mano_model": path_digest(tmp_path / "mano2" / "MANO_RIGHT.pkl")},
                {**base, "pen_fill": "none"}, {**base, "code": "0" * 16}]
    assert len({key, *(settings_key(v) for v in variants)}) == 5
    assert len(base["code"]) == 16 and code_fingerprint() == base["code"]
    # A stored clip is reused only for the same key and the same resolved hand template.
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    m = ClipMetrics(_sample_records(), num_frames=2, frame_has_anchor=np.array([True, True]),
                    penetration_mm=np.zeros(2))
    np.savez(run_dir / "c.npz", **m.to_npz_dict("metrics_contact_frax_"))
    (run_dir / "c.json").write_text(json.dumps({"settings_key": key, "methods": {"contact_frax": {}},
                                                "hand_template": "mano_mean"}), encoding="utf-8")
    assert load_clip(run_dir, "c", key, ["contact_frax"], "mano_mean") is not None
    assert load_clip(run_dir, "c", key, ["contact_frax"]) is not None
    assert load_clip(run_dir, "c", key, ["contact_frax"], "tools/subject_meshes/male/s1_rhand.ply") is None
    assert load_clip(run_dir, "c", "other", ["contact_frax"], "mano_mean") is None


def _save(path: Path, arrays: dict) -> Path:
    np.savez(path, **arrays)
    return path


# ----------------------------------------------------------------------------------------
# Real data (skipped unless EMR_GRAB_DIR and EMR_MANO_DIR are set)
# ----------------------------------------------------------------------------------------

REAL_SEQUENCE = "s1/banana_eat_1.npz"


def _real_available() -> bool:
    root, mano = os.environ.get(GRAB_DIR_ENV), os.environ.get(MANO_DIR_ENV)
    return bool(root and mano and (Path(root) / REAL_SEQUENCE).is_file())


real = pytest.mark.skipif(not _real_available(), reason=f"set ${GRAB_DIR_ENV} and ${MANO_DIR_ENV} (GRAB s1 + MANO)")


def _label_hand_distances(ep: GrabEpisode, rot_mode: str = "grab", step: int = 4) -> np.ndarray:
    """Distances (mm) from right-hand-labelled object vertices to the hand surface."""
    rh = ep.right_hand_object_contact()
    out = []
    for t in np.flatnonzero(rh.any(axis=1))[::step]:
        pose = ep.object_poses[t]
        rot = pose[:3, :3] if rot_mode == "grab" else pose[:3, :3].T
        pts = np.asarray(ep.object_mesh.vertices)[rh[t]] @ rot.T + pose[:3, 3]
        mesh = trimesh.Trimesh(ep.hand.vertices[t], ep.hand.faces, process=False)
        out.append(trimesh.proximity.closest_point(mesh, pts)[1])
    return 1000.0 * np.concatenate(out)


@real
def test_real_conventions() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ep = load_grab_sequence(REAL_SEQUENCE)
    assert ep.meta["hand_template"] in ("mano_mean", "tools/subject_meshes/male/s1_rhand.ply")
    assert ep.object_contact.shape[1] == len(ep.object_mesh.vertices)
    d_grab = _label_hand_distances(ep, "grab")
    d_other = _label_hand_distances(ep, "transposed")
    # The GRAB convention puts the labelled vertices within ~5 mm of the hand (mean MANO
    # shape: a few mm of hand-size error); the transposed rotation does not.
    assert np.median(d_grab) < 5.5 and np.median(d_other) > 1.5 * np.median(d_grab)
    # flat_hand_mean=False would add the MANO mean pose and move the fingers away.
    from extreme_motion_retargeting.human.mano import ManoAdapter as _Adapter

    curled = _Adapter(os.environ[MANO_DIR_ENV], flat_hand_mean=False)
    with pytest.raises(ValueError, match="flat_hand_mean"):
        load_grab_sequence(REAL_SEQUENCE, mano=curled)


@real
def test_real_fullpose_matches_pca() -> None:
    import smplx

    from extreme_motion_retargeting.human.mano import resolve_mano_path

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ep = load_grab_sequence(REAL_SEQUENCE, crop="none", window=(0, 400), hand_template="mean")
    raw = grab.load_grab_npz(Path(os.environ[GRAB_DIR_ENV]) / REAL_SEQUENCE)
    p = raw["rhand"]["params"]
    idx = np.asarray(ep.meta["source_frames"])
    path = resolve_mano_path()
    pca = smplx.MANO(model_path=str(path), is_rhand=True, use_pca=True, num_pca_comps=int(raw["n_comps"]),
                     flat_hand_mean=True, ext=path.suffix.lstrip("."))
    tt = lambda x: torch.as_tensor(np.asarray(x)[idx], dtype=torch.float32)  # noqa: E731
    with torch.no_grad():
        v = pca(global_orient=tt(p["global_orient"]), hand_pose=tt(p["hand_pose"]), transl=tt(p["transl"]),
                betas=torch.zeros(len(idx), 10)).vertices.numpy()
    assert np.abs(v - ep.hand.vertices).max() < 1e-5  # 0.01 mm


@real
def test_real_end_to_end_short_clip(tmp_path: Path) -> None:
    from extreme_motion_retargeting.eval.bench import evaluate_clip
    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
    from extreme_motion_retargeting.tasks.dexterous.solver import FraxRetargeter

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # The numbers below are for the mean MANO shape (the subject template moves the anchors).
        clip = make_grab_clip(REAL_SEQUENCE, max_frames=30, cache_dir=tmp_path, hand_template="mean")
    assert clip.num_frames == 30 and clip.anchors.active[15:].any()
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = FraxRetargeter(robot, SolverConfig()).retarget(clip.hand, clip.anchors)
    for name, q in (("frax", res.q), ("init", res.q_init)):
        s = evaluate_clip(robot, q, clip).summary()
        assert q.shape[0] == 30 and 0 < s["n_anchor_frames"] <= clip.anchors.num_anchor_frames, name
        assert s["pen_mm_median"] is not None and np.isfinite(s["gap_mm_median"]), name
    # The default per-frame hull on real data. banana's anchors are pinch slivers: on these 30
    # frames (9 anchor frames) even all anchors together span a hull of inradius 2.93 mm < 3 mm,
    # so the fallback finds no valid hull and the slice has no object (depth 0, no hard test).
    hulls = res.object_info["local_hulls"]
    assert hulls["frames_widened"] == hulls["frames"] == 30 and hulls["frames_with_anchors"] == 9
    assert hulls["frames_without_hull"] == 30 and hulls["num_hulls"] == 0
    d = res.diagnostics
    assert d["human_depth_mm_median"] == 0.0 and d["q_init_pen_reject_frac"] == 0.0


@real
def test_real_per_frame_hull_leaves_the_human_hand_shallower(tmp_path: Path) -> None:
    """Why the solver uses the per-frame hull, on real data (no solve): App. D's whole-clip hull
    holds the demonstrating hand deep inside it, the per-frame hull much less, and every per-frame
    hull is thick enough for the 3 mm hard test to act (inradius >= delta_max)."""
    from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
    from extreme_motion_retargeting.tasks.dexterous.pseudo_object import (
        LocalPseudoObject,
        PseudoObject,
        build_pseudo_object,
    )

    seq = "s1/cup_pour_1.npz"
    if not (Path(os.environ[GRAB_DIR_ENV]) / seq).is_file():
        pytest.skip(f"{seq} not in ${GRAB_DIR_ENV}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        clip = make_grab_clip(seq, max_frames=110, cache_dir=tmp_path)
    has = clip.anchors.active.any(axis=1)
    whole = PseudoObject.from_anchors(clip.hand, clip.anchors)
    local = build_pseudo_object(clip.hand, clip.anchors, SolverConfig())
    assert type(whole) is PseudoObject and isinstance(local, LocalPseudoObject)
    h_clip = whole.human_penetration(clip.hand)[has] * 1000.0
    h_local = local.human_penetration(clip.hand)[has] * 1000.0
    assert np.median(h_clip) > 8.0 and np.mean(h_clip > 3.0) > 0.9
    assert np.median(h_local) < 0.5 * np.median(h_clip)
    info = local.info()
    assert info["frames_without_hull"] == 0 and info["inradius_mm_min"] >= 3.0
