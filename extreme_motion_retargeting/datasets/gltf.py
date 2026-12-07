"""A small glTF 2.0 binary (``.glb``) reader in numpy: node hierarchy, animations, skins, meshes.

Only what HUMOTO's Blender exports use is read: one JSON chunk and one BIN chunk, tightly packed or
strided accessors (float / unsigned int / normalised unsigned components), node TRS (or matrix),
animation channels on ``translation`` / ``rotation`` / ``scale`` with ``LINEAR`` or ``STEP``
interpolation (``CUBICSPLINE`` is refused), skins (joints and inverse bind matrices) and
triangle-list mesh primitives. Rotations are glTF quaternions ``xyzw``.

Sampling (:meth:`GLBScene.global_transforms`) follows the glTF rules: a channel holds its first
value before its first key and its last value after its last key; ``LINEAR`` rotations are
interpolated by slerp (shortest arc).
"""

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
_GLB_MAGIC = 0x46546C67
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942


def read_glb(path: str | os.PathLike[str]) -> tuple[dict[str, Any], bytes]:
    """``(gltf json, binary chunk)`` of a ``.glb`` file."""
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ValueError(f"{Path(path).name}: not a glTF 2.0 binary file")
    off, js, bin_ = 12, None, b""
    while off < min(length, len(data)):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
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
    dtype = np.dtype(_COMPONENT[acc["componentType"]])
    width = _WIDTH[acc["type"]]
    count = int(acc["count"])
    if "bufferView" not in acc:
        return np.zeros((count, width), dtype)
    view = gltf["bufferViews"][acc["bufferView"]]
    if view.get("buffer", 0) != 0:
        raise ValueError("only the GLB's own binary buffer is supported")
    start = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(view.get("byteStride", 0) or dtype.itemsize * width)
    if acc.get("sparse"):
        raise ValueError("sparse accessors are not supported")
    if stride == dtype.itemsize * width:
        out = np.frombuffer(bin_, dtype, count=count * width, offset=start).reshape(count, width)
    else:
        raw = np.frombuffer(bin_, np.uint8, count=(count - 1) * stride + dtype.itemsize * width, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, (count, dtype.itemsize * width), (stride, 1))
        out = np.ascontiguousarray(rows).view(dtype).reshape(count, width)
    if acc.get("normalized") and dtype.kind == "u":
        return out.astype(np.float64) / np.iinfo(dtype).max
    return out.copy()


def trs_matrix(t: np.ndarray, q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``[..., 4, 4]`` = T R S from translations ``[..., 3]``, quaternions ``[..., 4]`` (xyzw), scales ``[..., 3]``."""
    t, q, s = np.asarray(t, np.float64), np.asarray(q, np.float64), np.asarray(s, np.float64)
    shape = np.broadcast_shapes(t.shape[:-1], q.shape[:-1], s.shape[:-1])
    R = Rotation.from_quat(np.broadcast_to(q, shape + (4,)).reshape(-1, 4)).as_matrix().reshape(shape + (3, 3))
    M = np.zeros(shape + (4, 4))
    M[..., :3, :3] = R * np.broadcast_to(s, shape + (3,))[..., None, :]
    M[..., :3, 3] = np.broadcast_to(t, shape + (3,))
    M[..., 3, 3] = 1.0
    return M


@dataclass
class Channel:
    """One glTF animation channel: the keyframes of a node's translation, rotation or scale."""
    node: int
    path: str  # translation / rotation / scale
    times: np.ndarray  # [K]
    values: np.ndarray  # [K, 3 or 4]
    interpolation: str

    def sample(self, t: np.ndarray) -> np.ndarray:
        t = np.clip(np.asarray(t, np.float64), self.times[0], self.times[-1])
        if len(self.times) == 1:
            return np.repeat(self.values[:1], len(t), axis=0)
        if self.interpolation == "STEP":
            k = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 1)
            return self.values[k]
        if self.path == "rotation":
            return Slerp(self.times, Rotation.from_quat(self.values))(t).as_quat()
        return np.stack([np.interp(t, self.times, self.values[:, i]) for i in range(self.values.shape[1])], axis=1)


@dataclass
class GLBScene:
    """Nodes, animations, skins and meshes of a ``.glb`` (module docstring)."""

    gltf: dict[str, Any]
    bin: bytes = field(repr=False)
    names: list[str] = field(default_factory=list)
    parents: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    order: list[int] = field(default_factory=list)  # parents before children
    rest_t: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    rest_q: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    rest_s: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    channels: list[Channel] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> GLBScene:
        js, bin_ = read_glb(path)
        nodes = js.get("nodes", [])
        n = len(nodes)
        parents = np.full(n, -1, np.int64)
        for i, node in enumerate(nodes):
            for c in node.get("children", []):
                parents[c] = i
        rest_t, rest_q, rest_s = np.zeros((n, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)), np.ones((n, 3))
        for i, node in enumerate(nodes):
            if "matrix" in node:
                M = np.asarray(node["matrix"], np.float64).reshape(4, 4).T  # column-major
                s = np.linalg.norm(M[:3, :3], axis=0)
                rest_t[i], rest_s[i] = M[:3, 3], s
                rest_q[i] = Rotation.from_matrix(M[:3, :3] / s).as_quat()
            else:
                rest_t[i] = node.get("translation", rest_t[i])
                rest_q[i] = node.get("rotation", rest_q[i])
                rest_s[i] = node.get("scale", rest_s[i])
        order: list[int] = []
        seen = np.zeros(n, bool)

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
                path_ = ch["target"]["path"]
                if path_ not in ("translation", "rotation", "scale") or "node" not in ch["target"]:
                    continue
                smp = anim["samplers"][ch["sampler"]]
                interp = smp.get("interpolation", "LINEAR")
                if interp not in ("LINEAR", "STEP"):
                    raise ValueError(f"{interp} interpolation is not supported")
                times = accessor(js, bin_, smp["input"])[:, 0].astype(np.float64)
                values = accessor(js, bin_, smp["output"]).astype(np.float64)
                channels.append(Channel(int(ch["target"]["node"]), path_, times, values, interp))
        return cls(js, bin_, [str(nd.get("name", f"node{i}")) for i, nd in enumerate(nodes)], parents, order,
                   rest_t, rest_q, rest_s, channels)

    def index(self, name: str) -> int:
        return self.names.index(name)

    @property
    def duration(self) -> float:
        return max((float(c.times[-1]) for c in self.channels), default=0.0)

    def key_times(self, node: int | None = None) -> np.ndarray:
        """Sorted distinct key times of the channels (of one node, or all)."""
        ts = [c.times for c in self.channels if node is None or c.node == node]
        return np.unique(np.concatenate(ts)) if ts else np.zeros(0)

    def local_trs(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per node ``[T, N, 3]`` translations, ``[T, N, 4]`` quaternions (xyzw), ``[T, N, 3]`` scales."""
        T = len(times)
        t = np.repeat(self.rest_t[None], T, axis=0)
        q = np.repeat(self.rest_q[None], T, axis=0)
        s = np.repeat(self.rest_s[None], T, axis=0)
        for c in self.channels:
            v = c.sample(times)
            {"translation": t, "rotation": q, "scale": s}[c.path][:, c.node] = v
        return t, q, s

    def global_transforms(self, times: np.ndarray, nodes: list[int] | None = None) -> np.ndarray:
        """``[T, N, 4, 4]`` node-to-world transforms at ``times`` (s); ``nodes`` limits the output
        (their ancestors are evaluated as needed)."""
        times = np.atleast_1d(np.asarray(times, np.float64))
        t, q, s = self.local_trs(times)
        local = trs_matrix(t, q, s)
        out = np.zeros_like(local)
        done = np.zeros(len(self.names), bool)
        need = set(range(len(self.names))) if nodes is None else set()
        for i in nodes or []:
            j = i
            while j >= 0:
                need.add(j)
                j = int(self.parents[j])
        for i in self.order:
            if i not in need:
                continue
            p = int(self.parents[i])
            out[:, i] = local[:, i] if p < 0 else out[:, p] @ local[:, i]
            done[i] = True
        return out

    def mesh_nodes(self) -> list[int]:
        return [i for i, nd in enumerate(self.gltf.get("nodes", [])) if "mesh" in nd]

    def mesh(self, mesh_index: int) -> dict[str, np.ndarray]:
        """Triangles of a mesh (all primitives joined): ``vertices`` ``[V, 3]``, ``faces`` ``[F, 3]`` and,
        when skinned, ``joints`` ``[V, 4]`` (skin joint slots) and ``weights`` ``[V, 4]``."""
        js, b = self.gltf, self.bin
        verts, faces, joints, weights = [], [], [], []
        base = 0
        for prim in js["meshes"][mesh_index]["primitives"]:
            if prim.get("mode", 4) != 4:
                raise ValueError("only triangle-list primitives are supported")
            v = accessor(js, b, prim["attributes"]["POSITION"]).astype(np.float64)
            f = (accessor(js, b, prim["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in prim
                 else np.arange(len(v)).reshape(-1, 3))
            verts.append(v)
            faces.append(f + base)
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
        ibm = (accessor(self.gltf, self.bin, sk["inverseBindMatrices"]).reshape(J, 4, 4).transpose(0, 2, 1)
               if "inverseBindMatrices" in sk else np.tile(np.eye(4), (J, 1, 1)))
        return {"joints": np.asarray(sk["joints"], np.int64), "inverse_bind": ibm.astype(np.float64)}


def skin_vertices(mesh: dict[str, np.ndarray], skin: dict[str, np.ndarray], globals_: np.ndarray,
                  select: np.ndarray | None = None) -> np.ndarray:
    """``[T, V, 3]`` linear-blend-skinned vertices (world) of ``mesh`` for node transforms ``globals_``
    ``[T, N, 4, 4]`` (glTF: the skinned mesh node's own transform is ignored)."""
    idx = np.arange(len(mesh["vertices"])) if select is None else np.asarray(select)
    v = np.concatenate([mesh["vertices"][idx], np.ones((len(idx), 1))], axis=1)
    J = globals_[:, skin["joints"]] @ skin["inverse_bind"][None]  # [T, J, 4, 4]
    w = mesh["weights"][idx]
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    j = mesh["joints"][idx]
    out = np.zeros((len(globals_), len(idx), 3))
    for k in range(j.shape[1]):
        M = J[:, j[:, k]]  # [T, V, 4, 4]
        out += w[None, :, k, None] * np.einsum("tvij,vj->tvi", M[..., :3, :], v)
    return out


__all__ = ["Channel", "GLBScene", "accessor", "read_glb", "skin_vertices", "trs_matrix"]
