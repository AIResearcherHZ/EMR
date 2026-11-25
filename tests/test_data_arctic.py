"""ARCTIC loader on the real data (skipped without ARCTIC and MANO)."""

from __future__ import annotations

import numpy as np
import pytest

SEQ = "s01/laptop_use_01"


def _arctic_ok() -> bool:
    try:
        from extreme_motion_retargeting.datasets.arctic import resolve_arctic_root
        from extreme_motion_retargeting.human.mano import resolve_mano_path

        p = resolve_mano_path(None)
        root = resolve_arctic_root(None)
        return (root / "raw_seqs" / f"{SEQ}.mano.npy").is_file() and p.with_name("MANO_LEFT.pkl").is_file()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _arctic_ok(), reason="needs ARCTIC and MANO")


@pytest.mark.parametrize("side", ["right", "left"])
def test_hands_match_arctic_mano_and_touch_the_object(side):
    import smplx
    import torch

    from extreme_motion_retargeting.contact.sources import proximity_contact
    from extreme_motion_retargeting.datasets.arctic import load_arctic_sequence, resolve_arctic_root
    from extreme_motion_retargeting.datasets.bodies import object_bodies
    from extreme_motion_retargeting.datasets.grab import MIRROR_X
    from extreme_motion_retargeting.human.mano import resolve_mano_path

    ep = load_arctic_sequence(SEQ, side=side, window=(100, 160), crop="none")
    assert ep.num_frames == 60 and [b.name for b in ep.object_bodies] == ["bottom", "top"]
    raw = np.load(resolve_arctic_root(None) / "raw_seqs" / f"{SEQ}.mano.npy", allow_pickle=True).item()[side]
    path = resolve_mano_path(None)
    layer = smplx.MANO(model_path=str(path if side == "right" else path.with_name("MANO_LEFT.pkl")),
                       is_rhand=side == "right", use_pca=False, flat_hand_mean=False)  # ARCTIC's own hand
    f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
    sl = slice(100, 160)
    v = layer(betas=f(np.broadcast_to(raw["shape"], (60, 10))), global_orient=f(raw["rot"][sl]),
              hand_pose=f(raw["pose"][sl]), transl=f(raw["trans"][sl])).vertices.detach().numpy()
    if side == "left":
        v = v @ MIRROR_X
    assert np.abs(ep.hand.vertices - v).max() < 1e-5
    # the hands rest on the object (the laptop is being opened on these frames)
    sd = proximity_contact(object_bodies(ep), 0.0045).signed_distance(ep.hand)
    assert np.median(sd.min(1)) < 0.003
