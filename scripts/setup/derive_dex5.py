"""Derive EMR's Unitree Dex5-1 URDFs: the vendor hands with clean collision shells and fingertip frames."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

from extreme_motion_retargeting._platform import link_or_copy
from extreme_motion_retargeting.paths import ASSETS_DIR

_spec = importlib.util.spec_from_file_location(
    "emr_setup_urdf_derive", Path(__file__).resolve().parent / "_urdf_derive.py"
)
_ud = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ud)
fixed_link_xml, load_mesh, slab_union, tip_offset_vertices = (
    _ud.fixed_link_xml,
    _ud.load_mesh,
    _ud.slab_union,
    _ud.tip_offset_vertices,
)

FINGERS, JOINT_RENAMES = {"thumb": 1, "index": 2, "middle": 3, "ring": 4, "pinky": 5}, {"Link_41L": "Roll_41L"}
TIP_BAND_M, CAP_M, PALM_SLAB_M, CAP_DORSAL_NY = 0.002, 0.006, 0.005, -0.3
_JOINT_RE = re.compile(r'(<joint\s+name=")([^"]+)("\s+type="[^"]+"\s*>)(.*?)(</joint>)', re.S)
_LIMIT_RE = re.compile(r"<limit\b[^>]*/>")


def _attr(tag: str, name: str) -> float | None:
    return None if (m := re.search(rf'\b{name}="([^"]+)"', tag)) is None else float(m.group(1))


def joint_limits(text: str) -> dict[str, dict[str, float]]:
    """``{joint: {lower, upper, effort, velocity, axis (3 floats)}}`` of a URDF text, after :data:`JOINT_RENAMES`."""
    out: dict[str, dict] = {}
    for m in _JOINT_RE.finditer(text):
        if (lim := _LIMIT_RE.search(m.group(4))) is not None:
            ax = re.search(r'<axis\s+xyz="([^"]+)"', m.group(4))
            out[JOINT_RENAMES.get(m.group(2), m.group(2))] = {
                **{k: _attr(lim.group(0), k) for k in ("lower", "upper", "effort", "velocity")},
                "axis": [float(a) for a in ax.group(1).split()] if ax else [0.0, 0.0, 1.0],
            }
    return out


def fix_joints(text: str, other: dict[str, dict[str, float]], s: str, o: str) -> tuple[str, dict]:
    """``text`` with :data:`JOINT_RENAMES` applied and every zero ``effort`` / ``velocity`` taken from the same joint of
    the other hand (``other``: :func:`joint_limits` of it; ``s`` / ``o``: this / the other side's letter). Returns the
    text and the changes made.
    """
    changes: dict[str, dict] = {}

    def fix(m: re.Match) -> str:
        name, body = JOINT_RENAMES.get(m.group(2), m.group(2)), m.group(4)
        if name != m.group(2):
            changes.setdefault(name, {})["renamed_from"] = m.group(2)
        lim, twin = _LIMIT_RE.search(body), (other.get(name[:-1] + o) if name.endswith(s) else None)
        if lim is not None and twin is not None:
            tag = lim.group(0)
            for key in ("effort", "velocity"):
                if (val := _attr(tag, key)) is not None and val <= 0.0 and (twin.get(key) or 0.0) > 0.0:
                    tag = re.sub(rf'\b{key}="[^"]+"', f'{key}="{twin[key]:g}"', tag)
                    changes.setdefault(name, {})[key] = twin[key]
            body = body.replace(lim.group(0), tag, 1)
        return f"{m.group(1)}{name}{m.group(3)}{body}{m.group(5)}"

    return _JOINT_RE.sub(fix, text), changes


def palmar_axis(limits: dict[str, float]):
    """Local side a distal link's flexion moves its fingertip (along +x) toward: axis x x-hat, signed by the joint's
    larger travel.
    """
    import numpy as np

    axis = np.asarray(limits["axis"], np.float64)
    side = np.cross(axis / np.linalg.norm(axis), [1.0, 0.0, 0.0])
    return (1.0 if abs(limits["upper"] or 0.0) >= abs(limits["lower"] or 0.0) else -1.0) * side / np.linalg.norm(side)


def derive(side: str, src_root: Path, dst_root: Path) -> dict:
    import numpy as np

    s = side[0].upper()
    o = "L" if s == "R" else "R"
    src, dst = src_root / f"Dex5-URDF-{s}", dst_root / f"Dex5-URDF-{s}"
    (dst / "collision").mkdir(parents=True, exist_ok=True)
    text = (src / f"Dex5-URDF-{s}.urdf").read_text(encoding="utf-8")
    other = joint_limits((src_root / f"Dex5-URDF-{o}" / f"Dex5-URDF-{o}.urdf").read_text(encoding="utf-8"))
    text, joint_fixes = fix_joints(text, other, s, o)
    limits, tips, extra, caps, hulls = joint_limits(text), {}, [], {}, {}
    for finger, k in FINGERS.items():
        link = f"Link_{k}4{s}"
        if f'<link name="{link}"' not in text:
            raise ValueError(f"{src.name}: no link {link}")
        xyz = tip_offset_vertices(load_mesh(src / "meshes" / f"{link}.STL").vertices, axis=0, band_m=TIP_BAND_M)
        tips[finger] = {"parent": link, "xyz_m": [round(float(x), 6) for x in xyz]}
        extra.append(fixed_link_xml(f"{finger}_tip_{s}", link, xyz))
        hull = load_mesh(src / "meshes" / f"{link}.STL").convex_hull
        keep = (hull.triangles_center[:, 0] > hull.vertices[:, 0].max() - CAP_M) & (
            hull.face_normals @ palmar_axis(limits[f"Pitch_{k}4{s}"]) >= CAP_DORSAL_NY
        )
        cap, name = hull.submesh([np.flatnonzero(keep)], append=True), f"{finger}_cap_{s}"
        cap.export(dst / "collision" / f"{name}.stl")
        caps[finger] = {"faces": int(keep.sum()), "area_mm2": round(float(cap.area * 1e6), 1)}
        extra.append(fixed_link_xml(name, link, collision_mesh=f"collision/{name}.stl"))
    n_vendor = text.count("<collision>")

    def collision_hull(m: re.Match) -> str:
        name = m.group(2)
        if name not in hulls:
            mesh = load_mesh(src / "meshes" / name)
            hull = (
                slab_union(mesh, axis=1, slab=PALM_SLAB_M, linspace=False)
                if name.startswith("base_link")
                else mesh.convex_hull
            )
            hull.export(dst / "collision" / (Path(name).stem + ".stl"))
            hulls[name] = {"faces": int(len(hull.faces)), "volume_ratio": round(float(mesh.volume / hull.volume), 3)}
        return f'{m.group(1)}<mesh filename="collision/{Path(name).stem}.stl"/>'

    out = re.sub(
        r'(<collision>\s*<origin[^>]*/>\s*<geometry>\s*)<mesh filename="meshes/([^"]+)"\s*/>',
        collision_hull,
        re.sub(r"</robot>\s*$", "".join(extra) + "</robot>\n", text),
    )
    if len(hulls) != n_vendor:
        raise ValueError(f"{src.name}: replaced {len(hulls)} of {n_vendor} collision meshes")
    urdf = dst / f"dex5_{side}_emr.urdf"
    urdf.write_text(out, encoding="utf-8")
    link_or_copy(src / "meshes", dst / "meshes", force=True)
    return {
        "urdf": urdf.relative_to(ASSETS_DIR).as_posix(),
        "tips": tips,
        "collision_hulls": hulls,
        "fingertip_caps": caps,
        "joint_fixes": joint_fixes,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", default="robots/unitree_dex5", help="vendor Dex5-1 folder (assets-relative)")
    p.add_argument("--dst", default="robots/unitree_dex5_emr", help="output folder (assets-relative)")
    args = p.parse_args()
    src, dst = ASSETS_DIR / args.src, ASSETS_DIR / args.dst
    info = {side: derive(side, src, dst) for side in ("right", "left")}
    (dst / "SOURCE.txt").write_text(
        f"Derived by scripts/setup/derive_dex5.py from {args.src} (unitree_ros dex5_1): the vendor URDFs plus fixed "
        f"fingertip links <finger>_tip_{{R,L}}, convex-hull collision meshes (collision/) and fingertip caps "
        f"<finger>_cap_{{R,L}}, the left ring abduction joint named Roll_41L and zero joint efforts / velocities "
        "taken from the other hand; meshes/ links to the vendor meshes.\n" + json.dumps(info, indent=1) + "\n",
        encoding="utf-8",
    )
    for side, d in info.items():
        print(side, d["urdf"], {f: t["xyz_m"] for f, t in d["tips"].items()})


if __name__ == "__main__":
    main()
