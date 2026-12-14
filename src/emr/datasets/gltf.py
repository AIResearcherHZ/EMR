"""A small glTF 2.0 binary (``.glb``) reader in numpy: node hierarchy, animations, skins, meshes."""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

_COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_GLB_MAGIC, _CHUNK_JSON, _CHUNK_BIN = 0x46546C67, 0x4E4F534A, 0x004E4942


def read_glb(path: str | os.PathLike[str]) -> tuple[dict[str, Any], bytes]:
    """``(gltf json, binary chunk)`` of a ``.glb`` file."""
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ValueError(f"{Path(path).name}: not a glTF 2.0 binary file")
    off, js, bin_ = 12, None, b""
    while off < min(length, len(data)):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8 : off + 8 + clen]
        if ctype == _CHUNK_JSON:
            js = json.loads(chunk.decode("utf-8"))
        elif ctype == _CHUNK_BIN and not bin_:
            bin_ = chunk
        off += 8 + clen
    if js is None:
        raise ValueError(f"{Path(path).name}: no JSON chunk")
    return js, bin_


def accessor(gltf: dict[str, Any], bin_: bytes, index: int) -> np.ndarray:
    """Accessor ``index`` as ``[count, width]`` (``float64`` for normalised / float data)."""
    acc = gltf["accessors"][index]
    dtype, width, count = np.dtype(_COMPONENT[acc["componentType"]]), _WIDTH[acc["type"]], int(acc["count"])
    if "bufferView" not in acc:
        return np.zeros((count, width), dtype)
    view = gltf["bufferViews"][acc["bufferView"]]
    if view.get("buffer", 0) != 0 or acc.get("sparse"):
        raise ValueError("unsupported glTF buffer or sparse accessor")
    start, elem = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0)), dtype.itemsize * width
    stride = int(view.get("byteStride", 0) or elem)
    out = (
        np.frombuffer(bin_, dtype, count=count * width, offset=start).reshape(count, width)
        if stride == elem
        else np.ascontiguousarray(
            np.lib.stride_tricks.as_strided(
                np.frombuffer(bin_, np.uint8, count=(count - 1) * stride + elem, offset=start),
                (count, elem),
                (stride, 1),
            )
        )
        .view(dtype)
        .reshape(count, width)
    )
    return (
        out.astype(np.float64) / np.iinfo(dtype.type).max
        if acc.get("normalized") and dtype.kind == "u"
        else out.copy()
    )


def trs_matrix(t: np.ndarray, q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``[..., 4, 4]`` = T R S from translations ``[..., 3]``, quaternions ``[..., 4]`` (xyzw), scales ``[..., 3]``."""
    t, q, s = np.asarray(t, np.float64), np.asarray(q, np.float64), np.asarray(s, np.float64)
    shape = np.broadcast_shapes(t.shape[:-1], q.shape[:-1], s.shape[:-1])
    R = Rotation.from_quat(np.broadcast_to(q, shape + (4,)).reshape(-1, 4)).as_matrix().reshape(shape + (3, 3))
    M = np.zeros(shape + (4, 4))
    M[..., :3, :3], M[..., :3, 3], M[..., 3, 3] = (
        R * np.broadcast_to(s, shape + (3,))[..., None, :],
        np.broadcast_to(t, shape + (3,)),
        1.0,
    )
    return M


@dataclass
class Channel:
    """One glTF animation channel: the keyframes of a node's translation, rotation or scale."""

    node: int
    path: str
    times: np.ndarray
    values: np.ndarray
    interpolation: str

    def sample(self, t: np.ndarray) -> np.ndarray:
        t = np.clip(np.asarray(t, np.float64), self.times[0], self.times[-1])
        if len(self.times) == 1:
            return np.repeat(self.values[:1], len(t), axis=0)
        if self.interpolation == "STEP":
            return self.values[np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 1)]
        return (
            Slerp(self.times, Rotation.from_quat(self.values))(t).as_quat()
            if self.path == "rotation"
            else np.stack([np.interp(t, self.times, self.values[:, i]) for i in range(self.values.shape[1])], axis=1)
        )


@dataclass
class GLBScene:
    """Nodes, animations, skins and meshes of a ``.glb`` (module docstring)."""

    gltf: dict[str, Any]
    bin: bytes = field(repr=False)
    names: list[str] = field(default_factory=list)
    parents: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    order: list[int] = field(default_factory=list)
    rest_t: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    rest_q: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    rest_s: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    channels: list[Channel] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> GLBScene:
        js, bin_ = read_glb(path)
        nodes = js.get("nodes", [])
        n, parents = len(nodes), np.full(len(nodes), -1, np.int64)
        rest_t, rest_q, rest_s = np.zeros((n, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)), np.ones((n, 3))
        for i, node in enumerate(nodes):
            for c in node.get("children", []):
                parents[c] = i
            if "matrix" in node:
                M = np.asarray(node["matrix"], np.float64).reshape(4, 4).T
                s = np.linalg.norm(M[:3, :3], axis=0)
                rest_t[i], rest_s[i], rest_q[i] = M[:3, 3], s, Rotation.from_matrix(M[:3, :3] / s).as_quat()
            else:
                rest_t[i], rest_q[i], rest_s[i] = (
                    node.get("translation", rest_t[i]),
                    node.get("rotation", rest_q[i]),
                    node.get("scale", rest_s[i]),
                )
        order, seen = [], np.zeros(n, bool)

        def visit(i: int) -> None:
            if not seen[i]:
                if parents[i] >= 0:
                    visit(int(parents[i]))
                seen[i] = True
                order.append(i)

        for i in range(n):
            visit(i)
        channels = []
        for anim in js.get("animations", []):
            for ch in anim["channels"]:
                if (path_ := ch["target"]["path"]) in ("translation", "rotation", "scale") and "node" in ch["target"]:
                    smp = anim["samplers"][ch["sampler"]]
                    if (interp := smp.get("interpolation", "LINEAR")) not in ("LINEAR", "STEP"):
                        raise ValueError(f"{interp} interpolation is not supported")
                    channels.append(
                        Channel(
                            int(ch["target"]["node"]),
                            path_,
                            accessor(js, bin_, smp["input"])[:, 0].astype(np.float64),
                            accessor(js, bin_, smp["output"]).astype(np.float64),
                            interp,
                        )
                    )
        return cls(
            js,
            bin_,
            [str(nd.get("name", f"node{i}")) for i, nd in enumerate(nodes)],
            parents,
            order,
            rest_t,
            rest_q,
            rest_s,
            channels,
        )

    def index(self, name: str) -> int:
        return self.names.index(name)

    @property
    def duration(self) -> float:
        return max((float(c.times[-1]) for c in self.channels), default=0.0)

    def key_times(self, node: int | None = None) -> np.ndarray:
        """Sorted distinct key times of the channels (of one node, or all)."""
        return (
            np.unique(np.concatenate(ts))
            if (ts := [c.times for c in self.channels if node is None or c.node == node])
            else np.zeros(0)
        )

    def local_trs(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per node ``[T, N, 3]`` translations, ``[T, N, 4]`` quaternions (xyzw), ``[T, N, 3]`` scales."""
        t, q, s = (np.repeat(x[None], len(times), axis=0) for x in (self.rest_t, self.rest_q, self.rest_s))
        for c in self.channels:
            {"translation": t, "rotation": q, "scale": s}[c.path][:, c.node] = c.sample(times)
        return t, q, s

    def global_transforms(self, times: np.ndarray, nodes: list[int] | None = None) -> np.ndarray:
        """``[T, N, 4, 4]`` node-to-world transforms at ``times`` (s); ``nodes`` limits the output (their ancestors are
        evaluated as needed).
        """
        local = trs_matrix(*self.local_trs(np.atleast_1d(np.asarray(times, np.float64))))
        out, need = np.zeros_like(local), (set(range(len(self.names))) if nodes is None else set())
        for j in nodes or []:
            while j >= 0:
                need.add(j)
                j = int(self.parents[j])
        for i in self.order:
            if i in need:
                out[:, i] = local[:, i] if (p := int(self.parents[i])) < 0 else out[:, p] @ local[:, i]
        return out

    def mesh_nodes(self) -> list[int]:
        return [i for i, nd in enumerate(self.gltf.get("nodes", [])) if "mesh" in nd]

    def mesh(self, mesh_index: int) -> dict[str, np.ndarray]:
        """Triangles of a mesh (all primitives joined): ``vertices`` ``[V, 3]``, ``faces`` ``[F, 3]`` and, when skinned,
        ``joints`` ``[V, 4]`` (skin joint slots) and ``weights`` ``[V, 4]``.
        """
        js, b, verts, faces, joints, weights, base = self.gltf, self.bin, [], [], [], [], 0
        for prim in js["meshes"][mesh_index]["primitives"]:
            if prim.get("mode", 4) != 4:
                raise ValueError("only triangle-list primitives are supported")
            v = accessor(js, b, prim["attributes"]["POSITION"]).astype(np.float64)
            verts.append(v)
            faces.append(
                (
                    accessor(js, b, prim["indices"]).reshape(-1, 3).astype(np.int64)
                    if "indices" in prim
                    else np.arange(len(v)).reshape(-1, 3)
                )
                + base
            )
            if "JOINTS_0" in prim["attributes"]:
                joints.append(accessor(js, b, prim["attributes"]["JOINTS_0"]).astype(np.int64))
                weights.append(accessor(js, b, prim["attributes"]["WEIGHTS_0"]).astype(np.float64))
            base += len(v)
        out = {"vertices": np.concatenate(verts), "faces": np.concatenate(faces)}
        if joints and len(joints) == len(verts):
            out["joints"], out["weights"] = np.concatenate(joints), np.concatenate(weights)
        return out

    def skin(self, skin_index: int = 0) -> dict[str, np.ndarray]:
        """``joints`` (node indices) and ``inverse_bind`` ``[J, 4, 4]`` of a skin."""
        sk = self.gltf["skins"][skin_index]
        J = len(sk["joints"])
        ibm = (
            accessor(self.gltf, self.bin, sk["inverseBindMatrices"]).reshape(J, 4, 4).transpose(0, 2, 1)
            if "inverseBindMatrices" in sk
            else np.tile(np.eye(4), (J, 1, 1))
        )
        return {"joints": np.asarray(sk["joints"], np.int64), "inverse_bind": ibm.astype(np.float64)}


def skin_vertices(
    mesh: dict[str, np.ndarray], skin: dict[str, np.ndarray], globals_: np.ndarray, select: np.ndarray | None = None
) -> np.ndarray:
    """``[T, V, 3]`` linear-blend-skinned vertices (world) of ``mesh`` for node transforms ``globals_`` ``[T, N, 4, 4]``
    (glTF: the skinned mesh node's own transform is ignored).
    """
    idx = np.arange(len(mesh["vertices"])) if select is None else np.asarray(select)
    v, J, w, j = (
        np.c_[mesh["vertices"][idx], np.ones(len(idx))],
        globals_[:, skin["joints"]] @ skin["inverse_bind"][None],
        mesh["weights"][idx],
        mesh["joints"][idx],
    )
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    return sum(w[None, :, k, None] * np.einsum("tvij,vj->tvi", J[:, j[:, k]][..., :3, :], v) for k in range(j.shape[1]))


__all__ = ["Channel", "GLBScene", "accessor", "read_glb", "skin_vertices", "trs_matrix"]
