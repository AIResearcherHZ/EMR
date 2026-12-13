"""Batched URDF forward kinematics in torch."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from emr.geometry.rotations import axis_angle_to_matrix, invert_transform
from emr.robots.urdf_xml import (
    GeometrySpec,
    JointSpec,
    URDFKinematics,
    aa_to_matrix_np,
    parse_urdf_xml,
    resolve_mesh_uri,
)


class KinematicTree(torch.nn.Module):
    """Forward kinematics of a URDF tree."""

    _origin: torch.Tensor
    _axis: torch.Tensor
    _src: torch.Tensor
    _mult: torch.Tensor
    _offset: torch.Tensor
    _kind: torch.Tensor
    _parent: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    _poly_row: torch.Tensor
    _poly_src: torch.Tensor
    _poly_coef: torch.Tensor

    def __init__(
        self,
        joints: list[JointSpec],
        root_link: str,
        collision: dict[str, list[GeometrySpec]],
        visual: dict[str, list[GeometrySpec]],
        base_link: str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        kin = URDFKinematics(joints, root_link, collision, visual, base_link=base_link)
        self._kin = kin
        self.root_link, self.base_link = kin.root_link, kin.base_link
        self.collision, self.visual = kin.collision, kin.visual
        self.joints = kin.joints
        self.link_names, self.link_index = kin.link_names, kin.link_index
        self.joint_names, self.joint_index = kin.joint_names, kin.joint_index
        self.declared_lower, self.declared_upper = kin.declared_lower, kin.declared_upper
        self._origin_np, self._axis_np = kin._origin_np, kin._axis_np
        self._src_np, self._mult_np, self._offset_np, self._kind_np = (
            kin._src_np,
            kin._mult_np,
            kin._offset_np,
            kin._kind_np,
        )
        self._parent_list = kin._parent_list
        self._poly_rows, self._poly_src_np, self._poly_coef_np = kin._poly_rows, kin._poly_src_np, kin._poly_coef_np
        for bname, arr, bdt in (
            ("_origin", self._origin_np, dtype),
            ("_axis", self._axis_np, dtype),
            ("_src", self._src_np, torch.long),
            ("_mult", self._mult_np, dtype),
            ("_offset", self._offset_np, dtype),
            ("_kind", self._kind_np, torch.long),
            ("_parent", self._parent_list, torch.long),
            ("lower", kin.lower_np, dtype),
            ("upper", kin.upper_np, dtype),
            ("_poly_row", self._poly_rows, torch.long),
            ("_poly_src", self._poly_src_np, torch.long),
            ("_poly_coef", self._poly_coef_np, dtype),
        ):
            self.register_buffer(bname, torch.as_tensor(arr, dtype=bdt))

    @classmethod
    def from_urdf(
        cls,
        path: str | Path,
        base_link: str | None = None,
        dtype: torch.dtype = torch.float32,
        coupling: Mapping[str, Any] | None = None,
    ) -> KinematicTree:
        """Parse ``path`` (meshes resolved next to the URDF, see :func:`resolve_mesh_uri`)."""
        joints, root_link, collision, visual = parse_urdf_xml(path, coupling=coupling)
        return cls(joints, root_link, collision, visual, base_link=base_link, dtype=dtype)

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def joint_values(self, theta: torch.Tensor) -> torch.Tensor:
        """Per-joint (all joints in ``self.joints`` order) values ``[B, J]``, mimic and coupling resolved."""
        q = theta[:, self._src] * self._mult + self._offset
        if self._poly_rows:
            x, val = theta[:, self._poly_src], self._poly_coef[:, -1].expand(theta.shape[0], len(self._poly_rows))
            for k in range(self._poly_coef.shape[1] - 2, -1, -1):
                val = val * x + self._poly_coef[:, k]
            q = q.index_copy(1, self._poly_row, val)
        return q

    def local_transforms(self, theta: torch.Tensor) -> torch.Tensor:
        """Parent-to-child transforms ``[B, J, 4, 4]`` of every joint."""
        qj = self.joint_values(theta)
        motion = torch.zeros(*qj.shape, 4, 4, dtype=qj.dtype, device=qj.device)
        motion[..., :3, :3] = axis_angle_to_matrix(self._axis * (qj * (self._kind == 1).to(qj.dtype))[..., None])
        motion[..., :3, 3], motion[..., 3, 3] = self._axis * (qj * (self._kind == 2).to(qj.dtype))[..., None], 1.0
        return self._origin @ motion

    def forward(self, theta: torch.Tensor, base_T: torch.Tensor | None = None) -> torch.Tensor:
        """Link poses ``[B, L, 4, 4]`` in the frame given by ``base_T``."""
        local, B = self.local_transforms(theta), theta.shape[0]
        poses = [torch.eye(4, dtype=theta.dtype, device=theta.device).expand(B, 4, 4)]
        for k, p in enumerate(self._parent_list):
            poses.append(poses[p] @ local[:, k])
        out = torch.stack(poses, dim=1)
        if self.base_link != self.root_link:
            out = invert_transform(out[:, self.link_index[self.base_link]])[:, None] @ out
        return base_T.expand(B, 4, 4)[:, None] @ out if base_T is not None else out

    def forward_dict(self, theta: torch.Tensor, base_T: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Same as :meth:`forward` but as ``{link name: [B, 4, 4]}``."""
        out = self.forward(theta, base_T)
        return {name: out[:, i] for i, name in enumerate(self.link_names)}

    def forward_numpy(self, theta: np.ndarray, base_T: np.ndarray | None = None) -> np.ndarray:
        """NumPy :meth:`forward`: link poses ``(B, L, 4, 4)`` for actuated angles ``theta`` ``(B, A)``."""
        return self._kin.forward_numpy(theta, base_T=base_T)


__all__ = ["GeometrySpec", "JointSpec", "KinematicTree", "URDFKinematics", "aa_to_matrix_np", "resolve_mesh_uri"]
