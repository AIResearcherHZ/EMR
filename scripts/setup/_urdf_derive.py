"""URDF snippets shared by the hand derivation scripts (derive_*.py)."""

from __future__ import annotations

import re
from pathlib import Path


def fixed_link_xml(name: str, parent: str, xyz=(0.0, 0.0, 0.0), collision_mesh: str | None = None) -> str:
    """URDF text of a link ``name`` (with an optional collision mesh) fixed to ``parent`` at ``xyz``."""
    body = (
        f'  <link name="{name}">\n    <collision>\n      <origin xyz="0 0 0" rpy="0 0 0"/>\n      <geometry>\n        '
        f'<mesh filename="{collision_mesh}"/>\n      </geometry>\n    </collision>\n  </link>\n'
        if collision_mesh
        else f'  <link name="{name}"/>\n'
    )
    return (
        body + f'  <joint name="{name}_fix" type="fixed">\n'
        f'    <origin xyz="{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}" rpy="0 0 0"/>\n'
        f'    <parent link="{parent}"/>\n    <child link="{name}"/>\n  </joint>\n'
    )


def append_links(text: str, links: list[str]) -> str:
    """URDF ``text`` with the ``links`` snippets (:func:`fixed_link_xml`) inserted before ``</robot>``."""
    return re.sub(r"</robot>\s*$", "".join(links) + "</robot>\n", text)


def point_collisions_at_link_shells(text: str, n_shells: int, label: str) -> str:
    """URDF ``text`` with every link's collision meshes pointed at ``collision/<link>.stl``; raises unless exactly
    ``n_shells`` collisions were pointed there."""
    out = re.sub(
        r'<link\s+name="([^"]+)"\s*>.*?</link>',
        lambda m: re.sub(
            r'(<collision>.*?<mesh\s+filename=")[^"]+(")',
            lambda c: f"{c.group(1)}collision/{m.group(1)}.stl{c.group(2)}",
            m.group(0),
            flags=re.S,
        ),
        text,
        flags=re.S,
    )
    if (n_coll := len(re.findall(r'<collision>.*?filename="collision/', out, flags=re.S))) != n_shells:
        raise ValueError(f"{label}: replaced {n_coll} of {n_shells} collision meshes")
    return out


def tip_offset_vertices(vertices, axis: int, band_m: float = 0.002):
    """Mean of the vertices within ``band_m`` of the furthest one along ``axis`` (a fingertip point)."""
    import numpy as np

    v = np.asarray(vertices, np.float64)
    return v[v[:, axis] > v[:, axis].max() - band_m].mean(0)


def convex_shell(mesh):
    """Watertight convex hull of ``mesh``'s vertices; near-duplicate CAD vertices (some L20 links) can leave qhull's
    hull open, so they are merged on a 0.1 um, then a 1 um grid if needed.
    """
    import numpy as np
    import trimesh

    hull, v = mesh.convex_hull, np.asarray(mesh.vertices, np.float64)
    for decimals in (7, 6):
        if not hull.is_watertight:
            hull = trimesh.convex.convex_hull(np.unique(np.round(v, decimals), axis=0))
    return hull


def slab_union(
    mesh, axis: int, slab: float = 0.005, pad: float = 0.001, *, linspace: bool = True, use_shell: bool = False
):
    """Union of the convex hulls of ``slab``-thick slices of ``mesh`` along ``axis`` (vertices plus dense surface
    samples, each slice widened by ``pad``).
    """
    import numpy as np
    import trimesh

    pts, _ = trimesh.sample.sample_surface_even(mesh, 120000, radius=0.0007, seed=0)
    v = np.concatenate([np.asarray(mesh.vertices), pts])
    lo, hi, parts = float(v[:, axis].min()), float(v[:, axis].max()), []
    edges = np.linspace(lo, hi, max(1, round((hi - lo) / slab)) + 1) if linspace else None
    spans = (
        list(zip(edges[:-1], edges[1:], strict=True))
        if linspace
        else [(float(a), float(a + slab)) for a in np.arange(lo, hi, slab)]
    )
    for a, b in spans:
        s = (v[:, axis] >= a - pad) & (v[:, axis] <= b + pad)
        if not linspace and s.sum() >= 4:
            parts.append(trimesh.convex.convex_hull(v[s]))
        elif linspace and s.sum() >= 4 and np.ptp(v[s], axis=0).min() > 1e-5:
            h = convex_shell(trimesh.PointCloud(v[s])) if use_shell else trimesh.convex.convex_hull(v[s])
            if h.is_volume:
                parts.append(h)
    out = trimesh.boolean.union(parts, engine="manifold")
    if not out.is_watertight:
        raise ValueError("palm slab union is not watertight")
    return out


def load_mesh(path: Path):
    import trimesh

    return trimesh.load(path, force="mesh")
