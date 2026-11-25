"""OakInk2 loader on the real data (skipped without OakInk2 and MANO)."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting.paths import CONFIG_DIR

MANIFEST = CONFIG_DIR / "datasets" / "oakink2_sub48.json"
CLIP_ID = "s01_A007_e87413a2_1647_assemble"  # a two-hand primitive of the manifest


def _oakink2_ok() -> bool:
    try:
        from extreme_motion_retargeting.datasets.oakink2 import read_oakink2_manifest, resolve_oakink2_root
        from extreme_motion_retargeting.human.mano import resolve_mano_path

        p = resolve_mano_path(None)
        root = resolve_oakink2_root(None)
        clip = {c["id"]: c for c in read_oakink2_manifest(MANIFEST)}[CLIP_ID]
        return (root / "anno_preview" / f"{clip['sequence']}.pkl").is_file() and p.with_name("MANO_LEFT.pkl").is_file()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _oakink2_ok(), reason="needs OakInk2 and MANO")


@pytest.mark.parametrize("side", ["right", "left"])
def test_hands_match_manotorch_convention_and_touch_the_object(side):
    import smplx
    import torch

    from extreme_motion_retargeting.contact.sources import ProximityContact
    from extreme_motion_retargeting.datasets.grab import MIRROR_X
    from extreme_motion_retargeting.datasets.oakink2 import (
        _quat_wxyz_to_rotvec,
        load_annotation,
        load_oakink2_clip,
        read_oakink2_manifest,
        resolve_oakink2_root,
    )
    from extreme_motion_retargeting.human.mano import resolve_mano_path

    clip = {c["id"]: c for c in read_oakink2_manifest(MANIFEST)}[CLIP_ID]
    ep = load_oakink2_clip(clip, side=side)
    fids = ep.meta["source_frames"]
    assert ep.num_frames == len(fids) and ep.meta["mirrored"] == ("x" if side == "left" else None)
    # The hand as OakInk2's manotorch layer builds it: flat_hand_mean MANO, lbs - J_0 + tsl.
    anno = load_annotation(str(resolve_oakink2_root(None) / "anno_preview" / f"{clip['sequence']}.pkl"))
    pre = "rh__" if side == "right" else "lh__"
    aa = _quat_wxyz_to_rotvec(np.stack([np.asarray(anno["raw_mano"][f][pre + "pose_coeffs"])[0] for f in fids]))
    tsl = np.stack([np.asarray(anno["raw_mano"][f][pre + "tsl"])[0] for f in fids])
    betas = np.asarray(anno["raw_mano"][fids[0]][pre + "betas"])[0]
    path = resolve_mano_path(None)
    layer = smplx.MANO(model_path=str(path if side == "right" else path.with_name("MANO_LEFT.pkl")),
                       is_rhand=side == "right", use_pca=False, flat_hand_mean=True)
    T = len(fids)
    f = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32)  # noqa: E731
    out = layer(betas=f(np.broadcast_to(betas, (T, 10))), global_orient=f(aa[:, 0]),
                hand_pose=f(aa[:, 1:].reshape(T, 45)), transl=torch.zeros(T, 3))
    v = out.vertices.detach().numpy() - out.joints.detach().numpy()[:, :1] + tsl[:, None]
    if side == "left":
        v = v @ MIRROR_X
    assert np.abs(ep.hand.vertices - v).max() < 1e-5
    # both hands hold the bread on this primitive
    sd = ProximityContact(ep.object_mesh, ep.object_poses, threshold=0.0045).signed_distance(ep.hand)
    assert np.mean(sd.min(1) < 0.005) > 0.8


def test_compact_annotation_cache_matches_the_pickle(tmp_path, monkeypatch):
    """The clip fields cached under CACHE_DIR (first read writes them, the second reads them back)
    equal the pickle's."""
    import extreme_motion_retargeting.paths as paths
    from extreme_motion_retargeting.datasets import oakink2 as OK

    monkeypatch.setattr(paths, "CACHE_DIR", tmp_path)
    clip = {c["id"]: c for c in OK.read_oakink2_manifest(MANIFEST)}[CLIP_ID]
    path = str(OK.resolve_oakink2_root(None) / "anno_preview" / f"{clip['sequence']}.pkl")
    full = OK.load_annotation(path)
    for _ in range(2):
        OK.load_clip_annotation.cache_clear()
        got = OK.load_clip_annotation(path)
        assert (tmp_path / OK.ANNO_CACHE_SUBDIR / f"{clip['sequence']}.npz").is_file()
        assert list(got["mocap_frame_id_list"]) == list(full["mocap_frame_id_list"])
        assert got["raw_mano"].keys() == full["raw_mano"].keys()
        for f in list(full["raw_mano"])[::997]:
            for k, v in full["raw_mano"][f].items():
                assert np.array_equal(got["raw_mano"][f][k], np.asarray(v))
        assert got["obj_transf"].keys() == full["obj_transf"].keys()
        for name, tr in full["obj_transf"].items():
            assert got["obj_transf"][name].keys() == tr.keys()
            for f in list(tr)[::997]:
                assert np.array_equal(got["obj_transf"][name][f], np.asarray(tr[f]))
    OK.load_clip_annotation.cache_clear()
