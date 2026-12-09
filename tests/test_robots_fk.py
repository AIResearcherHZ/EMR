"""Forward kinematics of extreme_motion_retargeting.robots.urdf_fk against yourdfpy."""

import numpy as np
import pytest
import torch
import yourdfpy

from extreme_motion_retargeting.geometry.rotations import axis_angle_to_matrix, make_transform
from extreme_motion_retargeting.paths import ASSETS_DIR
from extreme_motion_retargeting.robots.urdf_fk import KinematicTree

URDF = ASSETS_DIR / "robots" / "sharpa_wave" / "right_sharpa_wave.urdf"


@pytest.fixture(scope="module")
def tree() -> KinematicTree:
    return KinematicTree.from_urdf(URDF, dtype=torch.float64)


@pytest.fixture(scope="module")
def reference() -> yourdfpy.URDF:
    return yourdfpy.URDF.load(str(URDF), load_meshes=False)


def test_joint_metadata(tree: KinematicTree, reference: yourdfpy.URDF) -> None:
    assert tree.joint_names == list(reference.actuated_joint_names)
    assert tree.num_joints == 22 and len(tree.link_names) == len(reference.link_map)
    lower = [reference.joint_map[j].limit.lower for j in tree.joint_names]
    upper = [reference.joint_map[j].limit.upper for j in tree.joint_names]
    np.testing.assert_allclose(tree.lower.numpy(), lower)
    np.testing.assert_allclose(tree.upper.numpy(), upper)
    assert tree.root_link == "right_hand_C_MC"
    for link, specs in tree.collision.items():
        for spec in specs:
            assert spec.mesh_path is not None and spec.mesh_path.is_file(), link


def test_fk_matches_yourdfpy(tree: KinematicTree, reference: yourdfpy.URDF) -> None:
    rng = np.random.default_rng(0)
    theta = rng.uniform(tree.lower.numpy(), tree.upper.numpy(), size=(8, tree.num_joints))
    theta[0] = 0.0
    poses = tree(torch.as_tensor(theta)).numpy()
    for b in range(theta.shape[0]):
        reference.update_cfg(theta[b])
        for i, link in enumerate(tree.link_names):
            np.testing.assert_allclose(poses[b, i], reference.get_transform(link, tree.root_link), atol=1e-6, rtol=0)


def test_fk_float32_and_base_transform(tree: KinematicTree) -> None:
    theta = torch.rand(5, tree.num_joints, dtype=torch.float64) * (tree.upper - tree.lower) + tree.lower
    base = make_transform(
        axis_angle_to_matrix(torch.randn(5, 3, dtype=torch.float64)), torch.randn(5, 3, dtype=torch.float64)
    )
    ref = tree(theta)
    assert torch.allclose(tree(theta, base), base[:, None] @ ref, atol=1e-12)
    tree32 = KinematicTree.from_urdf(URDF)  # float32 default
    assert torch.allclose(tree32(theta.float()).double(), ref, atol=1e-5)
    as_dict = tree.forward_dict(theta)
    assert torch.allclose(as_dict["right_index_DP"], ref[:, tree.link_index["right_index_DP"]])


def test_base_link_reexpresses_poses(tree: KinematicTree) -> None:
    sub = KinematicTree.from_urdf(URDF, base_link="right_index_PP", dtype=torch.float64)
    theta = torch.rand(3, tree.num_joints, dtype=torch.float64)
    full = tree(theta)
    rel = torch.linalg.inv(full[:, tree.link_index["right_index_PP"]])[:, None] @ full
    assert torch.allclose(sub(theta), rel, atol=1e-12)
    assert torch.allclose(
        sub(theta)[:, sub.link_index["right_index_PP"]], torch.eye(4, dtype=torch.float64).expand(3, 4, 4), atol=1e-12
    )


def test_fk_is_differentiable(tree: KinematicTree) -> None:
    theta = torch.zeros(2, tree.num_joints, dtype=torch.float64, requires_grad=True)
    tree(theta)[:, tree.link_index["right_index_fingertip"], :3, 3].sum().backward()
    assert torch.isfinite(theta.grad).all()
    assert theta.grad[:, tree.joint_index["right_index_MCP_FE"]].abs().sum() > 0
