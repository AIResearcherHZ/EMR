"""Derive EMR's Unitree Dex5-1 URDFs: the vendor hands with clean collision shells and fingertip frames.

The Dex5-1 URDFs of unitree_ros (``<assets>/robots/unitree_dex5/Dex5-URDF-{R,L}``) have no frame
at the fingertips, which the dexterous task (tip keypoints, the Eq. 8 thumb map) and every
keypoint baseline need. This writes ``<assets>/robots/unitree_dex5_emr/Dex5-URDF-{R,L}/`` with the
vendor URDF plus one fixed link per finger, ``<finger>_tip_{R,L}``, on the distal link
(``Link_<k>4``) at its fingertip: the mean of the distal mesh's vertices within 2 mm of its far end
along the link's x axis (the axis the finger extends along). ``meshes`` is a relative symlink to the
vendor folder (on Windows without the symlink privilege a junction, else a copy), so the visual mesh paths
stay as they are.

Collision: the vendor meshes are CAD exports with internal parts (finger links of 2 to 6 separate
pieces, the palm of about 750; 25 to 50% of their area lies more than 1.5 mm inside the link's convex
hull). EMR samples the collision surfaces for the pads, their palmar faces and the hand-object
penetration, so internal faces count as surface there. Each link's collision geometry is therefore
its convex hull (``collision/<link>.stl``, meters); the visuals stay the vendor meshes. The phalanges
are close to convex. The palm is not: its lower half (toward the wrist) stands 29 mm above the
knuckle line on the palmar side, its upper half 2 to 5 mm, and one hull would fill the upper palm by
8 to 13 mm. The palm's collision mesh is therefore the union (manifold) of the convex hulls of
5 mm slabs along its y axis (the finger direction), each from the vertices and dense surface samples
in the slab +-1 mm; it follows the vendor palm surface to about 1 mm.

Fingertip caps (both hands): SHARPA Wave's distal pad includes an elastomer that wraps the
fingertip's end, and all of it counts as the palmar face (App. G). Dex5's distal links have no such
part, and its fingertip end, where its contacts land, faces along the finger (normals 70 to 95 deg
from the palmar direction), so none of it would count. Each distal link gets a fixed child
``<finger>_cap_{R,L}`` whose collision mesh is the part of the link's hull within ``CAP_M`` (6 mm) of its
far end along x, without the dorsal faces (normal along the palmar side < -0.3; the palmar side of a
distal link is the side its flexion moves the fingertip toward, from the distal joint's axis and
limits: local +y on both Dex5 hands); the robot config lists the right caps as the distal pad's
extra component, like the SHARPA elastomer. The left caps keep the two URDFs alike for users of the
left hand (EMR itself solves a left hand on the mirrored right one).

Vendor metadata fixes: the left URDF names the ring finger's abduction joint ``Link_41L`` (its child
link's name) and is written with ``Roll_41L`` like the other abduction joints; the right URDF has
``effort="0"`` on its 16 non-thumb joints and ``velocity="0"`` on ``Roll_41R`` / ``Roll_51R`` (a
velocity-aware consumer reads that as "cannot move"), so a zero effort or velocity takes the value of
the same joint on the other hand (the left URDF has them all: effort 0.93, abduction 0.76794 rad/s).
Deterministic; rerun after the vendor assets change.

    uv run python scripts/setup/derive_dex5.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import trimesh

from extreme_motion_retargeting._platform import link_or_copy
from extreme_motion_retargeting.paths import ASSETS_DIR

FINGERS = {"thumb": 1, "index": 2, "middle": 3, "ring": 4, "pinky": 5}
TIP_BAND_M = 0.002
CAP_M = 0.006
PALM_SLAB_M = 0.005
CAP_DORSAL_NY = -0.3


JOINT_RENAMES = {"Link_41L": "Roll_41L"}  # vendor joint named after its child link
_JOINT_RE = re.compile(r'(<joint\s+name=")([^"]+)("\s+type="[^"]+"\s*>)(.*?)(</joint>)', re.S)
_LIMIT_RE = re.compile(r"<limit\b[^>]*/>")


def _attr(tag: str, name: str) -> float | None:
    m = re.search(rf'\b{name}="([^"]+)"', tag)
    return None if m is None else float(m.group(1))


def joint_limits(text: str) -> dict[str, dict[str, float]]:
    """``{joint: {lower, upper, effort, velocity, axis (3 floats)}}`` of a URDF text, after :data:`JOINT_RENAMES`."""
    out: dict[str, dict] = {}
    for m in _JOINT_RE.finditer(text):
        lim = _LIMIT_RE.search(m.group(4))
        if lim is None:
            continue
        ax = re.search(r'<axis\s+xyz="([^"]+)"', m.group(4))
        out[JOINT_RENAMES.get(m.group(2), m.group(2))] = {
            **{k: _attr(lim.group(0), k) for k in ("lower", "upper", "effort", "velocity")},
            "axis": [float(a) for a in ax.group(1).split()] if ax else [0.0, 0.0, 1.0],
        }
    return out


def fix_joints(text: str, other: dict[str, dict[str, float]], s: str, o: str) -> tuple[str, dict]:
    """``text`` with :data:`JOINT_RENAMES` applied and every zero ``effort`` / ``velocity`` taken from the same
    joint of the other hand (``other``: :func:`joint_limits` of it; ``s`` / ``o``: this / the other side's
    letter). Returns the text and the changes made."""
    changes: dict[str, dict] = {}

    def fix(m: re.Match) -> str:
        name = JOINT_RENAMES.get(m.group(2), m.group(2))
        body = m.group(4)
        if name != m.group(2):
            changes.setdefault(name, {})["renamed_from"] = m.group(2)
        lim = _LIMIT_RE.search(body)
        twin = other.get(name[:-1] + o) if name.endswith(s) else None
        if lim is not None and twin is not None:
            tag = lim.group(0)
            for key in ("effort", "velocity"):
                val = _attr(tag, key)
                if val is not None and val <= 0.0 and (twin.get(key) or 0.0) > 0.0:
                    tag = re.sub(rf'\b{key}="[^"]+"', f'{key}="{twin[key]:g}"', tag)
                    changes.setdefault(name, {})[key] = twin[key]
            body = body.replace(lim.group(0), tag, 1)
        return f"{m.group(1)}{name}{m.group(3)}{body}{m.group(5)}"

    return _JOINT_RE.sub(fix, text), changes


def palmar_axis(limits: dict[str, float]) -> np.ndarray:
    """Local side a distal link's flexion moves its fingertip (along +x) toward: axis x x-hat, signed by the
    joint's larger travel."""
    axis = np.asarray(limits["axis"], np.float64)
    side = np.cross(axis / np.linalg.norm(axis), [1.0, 0.0, 0.0])
    sign = 1.0 if abs(limits["upper"] or 0.0) >= abs(limits["lower"] or 0.0) else -1.0
    return sign * side / np.linalg.norm(side)


def tip_offset(mesh_path: Path) -> np.ndarray:
    v = np.asarray(trimesh.load(mesh_path, force="mesh").vertices, np.float64)
    return v[v[:, 0] > v[:, 0].max() - TIP_BAND_M].mean(0)


def slab_union(mesh: trimesh.Trimesh, axis: int = 1, slab: float = PALM_SLAB_M, pad: float = 0.001) -> trimesh.Trimesh:
    """Union of the convex hulls of ``slab``-thick slices of ``mesh`` along ``axis`` (vertices plus
    dense surface samples, each slice widened by ``pad``)."""
    pts, _ = trimesh.sample.sample_surface_even(mesh, 120000, radius=0.0007, seed=0)
    v = np.concatenate([np.asarray(mesh.vertices), pts])
    lo, hi = v[:, axis].min(), v[:, axis].max()
    parts = []
    for a in np.arange(lo, hi, slab):
        s = (v[:, axis] >= a - pad) & (v[:, axis] <= a + slab + pad)
        if s.sum() >= 4:
            parts.append(trimesh.convex.convex_hull(v[s]))
    out = trimesh.boolean.union(parts, engine="manifold")
    if not out.is_watertight:
        raise ValueError("palm slab union is not watertight")
    return out


def derive(side: str, src_root: Path, dst_root: Path) -> dict:
    s = side[0].upper()
    o = "L" if s == "R" else "R"
    src = src_root / f"Dex5-URDF-{s}"
    dst = dst_root / f"Dex5-URDF-{s}"
    dst.mkdir(parents=True, exist_ok=True)
    text = (src / f"Dex5-URDF-{s}.urdf").read_text(encoding="utf-8")
    other = joint_limits((src_root / f"Dex5-URDF-{o}" / f"Dex5-URDF-{o}.urdf").read_text(encoding="utf-8"))
    text, joint_fixes = fix_joints(text, other, s, o)
    limits = joint_limits(text)
    tips, extra = {}, []
    for finger, k in FINGERS.items():
        link = f"Link_{k}4{s}"
        if f'<link name="{link}"' not in text:
            raise ValueError(f"{src.name}: no link {link}")
        xyz = tip_offset(src / "meshes" / f"{link}.STL")
        tips[finger] = {"parent": link, "xyz_m": [round(float(x), 6) for x in xyz]}
        name = f"{finger}_tip_{s}"
        extra.append(f'  <link name="{name}"/>\n'
                     f'  <joint name="{name}_fix" type="fixed">\n'
                     f'    <origin xyz="{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}" rpy="0 0 0"/>\n'
                     f'    <parent link="{link}"/>\n'
                     f'    <child link="{name}"/>\n'
                     f'  </joint>\n')
    (dst / "collision").mkdir(parents=True, exist_ok=True)
    caps = {}
    for finger, k in FINGERS.items():
        link = f"Link_{k}4{s}"
        palmar = palmar_axis(limits[f"Pitch_{k}4{s}"])
        hull = trimesh.load(src / "meshes" / f"{link}.STL", force="mesh").convex_hull
        c = hull.triangles_center
        keep = (c[:, 0] > hull.vertices[:, 0].max() - CAP_M) & (hull.face_normals @ palmar >= CAP_DORSAL_NY)
        cap = hull.submesh([np.flatnonzero(keep)], append=True)
        cap.export(dst / "collision" / f"{finger}_cap_{s}.stl")
        caps[finger] = {"faces": int(keep.sum()), "area_mm2": round(float(cap.area * 1e6), 1)}
        name = f"{finger}_cap_{s}"
        extra.append(f'  <link name="{name}">\n'
                     f'    <collision>\n      <origin xyz="0 0 0" rpy="0 0 0"/>\n'
                     f'      <geometry>\n        <mesh filename="collision/{name}.stl"/>\n      </geometry>\n'
                     f'    </collision>\n  </link>\n'
                     f'  <joint name="{name}_fix" type="fixed">\n'
                     f'    <origin xyz="0 0 0" rpy="0 0 0"/>\n'
                     f'    <parent link="{link}"/>\n'
                     f'    <child link="{name}"/>\n'
                     f'  </joint>\n')
    n_vendor = text.count("<collision>")
    out = re.sub(r"</robot>\s*$", "".join(extra) + "</robot>\n", text)
    # collision: convex hull of each link mesh
    hulls = {}

    def collision_hull(m: re.Match) -> str:
        name = m.group(2)
        if name not in hulls:
            mesh = trimesh.load(src / "meshes" / name, force="mesh")
            hull = slab_union(mesh) if name.startswith("base_link") else mesh.convex_hull  # the palm: slab union
            hull.export(dst / "collision" / (Path(name).stem + ".stl"))
            hulls[name] = {"faces": int(len(hull.faces)), "volume_ratio": round(float(mesh.volume / hull.volume), 3)}
        return f'{m.group(1)}<mesh filename="collision/{Path(name).stem}.stl"/>'

    out = re.sub(r'(<collision>\s*<origin[^>]*/>\s*<geometry>\s*)<mesh filename="meshes/([^"]+)"\s*/>', collision_hull, out)
    if len(hulls) != n_vendor:
        raise ValueError(f"{src.name}: replaced {len(hulls)} of {n_vendor} collision meshes")
    urdf = dst / f"dex5_{side}_emr.urdf"
    urdf.write_text(out, encoding="utf-8")
    link_or_copy(src / "meshes", dst / "meshes", force=True)
    return {"urdf": urdf.relative_to(ASSETS_DIR).as_posix(), "tips": tips, "collision_hulls": hulls,
            "fingertip_caps": caps, "joint_fixes": joint_fixes}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="robots/unitree_dex5", help="vendor Dex5-1 folder (assets-relative)")
    p.add_argument("--dst", default="robots/unitree_dex5_emr", help="output folder (assets-relative)")
    args = p.parse_args()
    src, dst = ASSETS_DIR / args.src, ASSETS_DIR / args.dst
    info = {side: derive(side, src, dst) for side in ("right", "left")}
    (dst / "SOURCE.txt").write_text(
        f"Derived by scripts/setup/derive_dex5.py from {args.src} (unitree_ros dex5_1): the vendor URDFs plus fixed "
        "fingertip links <finger>_tip_{R,L}, convex-hull collision meshes (collision/) and fingertip caps "
        "<finger>_cap_{R,L}, the left ring abduction joint named Roll_41L and zero joint efforts / velocities taken "
        "from the other hand; meshes/ links to the vendor meshes.\n" + json.dumps(info, indent=1) + "\n", encoding="utf-8")
    for side, d in info.items():
        print(side, d["urdf"], {f: t["xyz_m"] for f, t in d["tips"].items()})


if __name__ == "__main__":
    main()
