"""Convex-parts folders per dataset: a HUMOTO clip never reads GRAB's parts (the datasets share object names)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from extreme_motion_retargeting.tasks.hoi.floating import FloatingHandSolver, parts_setting


def test_parts_setting() -> None:
    assert parts_setting("grab") == "object_parts"
    assert parts_setting("arctic", True) == "object_parts_arctic"
    assert parts_setting("humoto") == "object_parts_humoto"
    assert parts_setting("humoto", True) == "object_parts_humoto"
    assert parts_setting(None) == "object_parts" and parts_setting(None, True) == "object_parts_arctic"
    with pytest.raises(ValueError):
        parts_setting("oakink")


def _clip(dataset: str, bodies: tuple = ()) -> SimpleNamespace:
    ep = SimpleNamespace(meta={"dataset": dataset, "object": "mug"}, object_bodies=list(bodies))
    return SimpleNamespace(dexterous={"right": SimpleNamespace(episode=ep)})


def test_floating_parts_dir() -> None:
    grab_only = FloatingHandSolver(object_parts="grab_parts", object_parts_arctic="arctic_parts")
    assert grab_only.parts_dir(_clip("grab"), "right").name == "grab_parts"
    assert grab_only.parts_dir(_clip("arctic", ("top", "bottom")), "right").name == "arctic_parts"
    # the HUMOTO "mug" must not resolve to GRAB's "mug": no HUMOTO folder, no parts
    assert grab_only.parts_dir(_clip("humoto"), "right") is None
    both = FloatingHandSolver(object_parts="grab_parts", object_parts_humoto="humoto_parts")
    assert both.parts_dir(_clip("humoto"), "right").name == "humoto_parts"
    assert both.parts_dir(_clip("grab"), "right").name == "grab_parts"


def test_floating_needs_humoto_parts() -> None:
    """With only GRAB's folder, the keypoints preset stops on a HUMOTO clip instead of using GRAB's parts."""
    solver = FloatingHandSolver(object_parts="grab_parts")
    solver._setup = lambda: None
    solver._pipe = SimpleNamespace(needs_keypoints=lambda names: True)
    solver._pipeline_name = lambda preset: preset
    with pytest.raises(ValueError, match="object_parts_humoto"):
        solver.solve(_clip("humoto"), "right", preset="keypoints")


def test_methods_accept_humoto_parts() -> None:
    from extreme_motion_retargeting.tasks.hoi.hand_first import DEFAULTS as HF
    from extreme_motion_retargeting.tasks.hoi.hand_first import HandFirstMethod

    assert "object_parts_humoto" in HF
    m = HandFirstMethod("unitree_g1_sharpa_wave", {"object_parts_humoto": "humoto_parts"})
    assert m.config["object_parts_humoto"] == "humoto_parts"
