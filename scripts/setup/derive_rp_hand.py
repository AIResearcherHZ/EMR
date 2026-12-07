"""Derive EMR's RoboParty RP Hand (DH116S) URDFs: clean collision shells and fingertip frames.

The DH116S URDFs of Roboparty/rp_dexhand (``<assets>/robots/rp_hand/DH116S-{R,L}000-A1``) use ROS
``package://`` URIs, carry internal CAD assemblies / hollow pad shells in their collision meshes,
and have no frame at the fingertips (needed by the dexterous task's tip keypoints, the Eq. 8 thumb
map, and keypoint baselines).

This writes ``<assets>/robots/rp_hand_emr/DH116S-{R,L}000-A1/rp_hand_{right,left}_emr.urdf``:

* **Kinematics & mimic coupling unchanged**: 6 independent active joints (``finger11``, ``finger12``,
  ``finger21``, ``finger31``, ``finger41``, ``finger51``) and 5 linear ``<mimic>`` follower joints
  (``finger13``, ``finger22``, ``finger32``, ``finger42``, ``finger52``), plus the 5 fixed elastomer
  pad links (``finger14_link``, ``finger23_link``, ``finger33_link``, ``finger43_link``,
  ``finger53_link``).
* **Fingertip frames**: one fixed link per finger, ``<finger>_tip_{R,L}``, on the distal phalanx
  link (``finger13_link`` for the thumb, ``finger{2..5}2_link`` for index..pinky) at the mean of the
  distal phalanx + elastomer pad vertices within 2 mm of the far end along the link's ``+z`` axis
  (the axis every DH116S phalanx extends along).
* **DIP frames** (index..pinky): the PIP drives one rigid link that spans the human middle and
  distal phalanges (no DIP joint). A fixed link ``<finger>_dip_{R,L}`` on ``finger{2..5}2_link`` marks
  where a human DIP would sit, on the chord from the PIP (the link origin) to the fingertip frame at
  ``DIP_FRACTION`` of its length: the 21-keypoint consumers (the keypoints + object mesh mode,
  keypoint baselines, keypoint metrics) need a DIP keypoint.
* **Collision shells**: ``meshes/`` is a relative symlink to the vendor ``meshes/`` directory so
  visual meshes stay untouched; each phalanx and elastomer link's collision mesh is its watertight
  convex hull (``collision/<link>.stl``, meters) so internal CAD faces and inner shell cavities do
  not count as surface samples; the palm (``base_link``) has a 16-19 mm palmar step between its
  lower actuator housing and upper palm, so its collision mesh is the watertight manifold union of
  5 mm convex-hull slabs along ``+z`` (the finger axis), matching ``derive_dex5.py``.

Deterministic; rerun after the vendor assets change::

    uv run python scripts/setup/derive_rp_hand.py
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

# (distal phalanx link, fixed elastomer pad link) per finger
FINGER_DISTAL: dict[str, tuple[str, str]] = {
    "thumb": ("finger13_link", "finger14_link"),
    "index": ("finger22_link", "finger23_link"),
    "middle": ("finger32_link", "finger33_link"),
    "ring": ("finger42_link", "finger43_link"),
    "pinky": ("finger52_link", "finger53_link"),
}
TIP_BAND_M = 0.002
PALM_SLAB_M = 0.005
# Share of the middle phalanx in the PIP -> fingertip chord of the MANO mean hand (index 0.465,
# middle 0.469, ring 0.490, pinky 0.486).
DIP_FRACTION = 0.48


def tip_offset(meshes_dir: Path, distal_link: str, pad_link: str) -> np.ndarray:
    m_dist = trimesh.load(meshes_dir / f"{distal_link}.STL", force="mesh")
    m_pad = trimesh.load(meshes_dir / f"{pad_link}.STL", force="mesh")
    v = np.concatenate([np.asarray(m_dist.vertices, np.float64), np.asarray(m_pad.vertices, np.float64)], axis=0)
    return v[v[:, 2] > v[:, 2].max() - TIP_BAND_M].mean(0)


def slab_union(mesh: trimesh.Trimesh, axis: int = 2, slab: float = PALM_SLAB_M, pad: float = 0.001) -> trimesh.Trimesh:
    """Watertight union of convex hulls of ``slab``-thick slices of ``mesh`` along ``axis`` (+z)."""
    pts, _ = trimesh.sample.sample_surface_even(mesh, 120000, radius=0.0007, seed=0)
    v = np.concatenate([np.asarray(mesh.vertices), pts])
    lo, hi = float(v[:, axis].min()), float(v[:, axis].max())
    n_slabs = max(1, round((hi - lo) / slab))
    edges = np.linspace(lo, hi, n_slabs + 1)
    parts = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        s = (v[:, axis] >= a - pad) & (v[:, axis] <= b + pad)
        if s.sum() >= 4 and np.ptp(v[s], axis=0).min() > 1e-5:
            h = trimesh.convex.convex_hull(v[s])
            if h.is_volume:
                parts.append(h)
    out = trimesh.boolean.union(parts, engine="manifold")
    if not out.is_watertight:
        raise ValueError("palm slab union is not watertight")
    return out


def derive(side: str, src_root: Path, dst_root: Path) -> dict:
    s = side[0].upper()
    pkg = f"DH116S-{s}000-A1"
    src = src_root / pkg
    dst = dst_root / pkg
    dst.mkdir(parents=True, exist_ok=True)
    text = (src / "urdf" / f"{pkg}.urdf").read_text(encoding="utf-8")
    pkg_prefix = f"package://{pkg}/"
    if pkg_prefix not in text:
        raise ValueError(f"{pkg}.urdf: expected mesh URIs under {pkg_prefix}")
    # Make visual & collision URIs relative to dst/ (where meshes/ and collision/ live)
    text = text.replace(pkg_prefix, "")

    tips, extra = {}, []
    for finger, (distal_link, pad_link) in FINGER_DISTAL.items():
        if f'name="{distal_link}"' not in text:
            raise ValueError(f"{pkg}: no link {distal_link}")
        xyz = tip_offset(src / "meshes", distal_link, pad_link)
        tips[finger] = {"parent": distal_link, "xyz_m": [round(float(x), 6) for x in xyz]}
        frames = [(f"{finger}_tip_{s}", xyz)]
        if finger != "thumb":
            dip = DIP_FRACTION * xyz  # the link origin is the PIP
            tips[finger]["dip_xyz_m"] = [round(float(x), 6) for x in dip]
            frames.append((f"{finger}_dip_{s}", dip))
        for name, p in frames:
            extra.append(
                f'  <link name="{name}"/>\n'
                f'  <joint name="{name}_fix" type="fixed">\n'
                f'    <origin xyz="{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" rpy="0 0 0"/>\n'
                f'    <parent link="{distal_link}"/>\n'
                f'    <child link="{name}"/>\n'
                f'  </joint>\n'
            )

    (dst / "collision").mkdir(parents=True, exist_ok=True)
    n_vendor = text.count("<collision>")
    out = re.sub(r"</robot>\s*$", "".join(extra) + "</robot>\n", text)
    hulls = {}

    def collision_hull(m: re.Match) -> str:
        name = m.group(2)
        if name not in hulls:
            mesh = trimesh.load(src / "meshes" / name, force="mesh")
            hull = slab_union(mesh, axis=2) if name.startswith("base_link") else mesh.convex_hull
            hull.export(dst / "collision" / (Path(name).stem + ".stl"))
            vol_ratio = float(mesh.volume / hull.volume) if mesh.is_watertight and hull.volume > 0 else None
            hulls[name] = {"faces": int(len(hull.faces)), "volume_ratio": None if vol_ratio is None else round(vol_ratio, 3)}
        return f'{m.group(1)}<mesh filename="collision/{Path(name).stem}.stl" />'

    out = re.sub(
        r'(<collision>\s*<origin[^>]*/>\s*<geometry>\s*)<mesh\s+filename="meshes/([^"]+)"\s*/>',
        collision_hull,
        out,
    )
    if len(hulls) != n_vendor:
        raise ValueError(f"{pkg}: replaced {len(hulls)} of {n_vendor} collision meshes")
    urdf = dst / f"rp_hand_{side}_emr.urdf"
    urdf.write_text(out, encoding="utf-8")
    link_or_copy(src / "meshes", dst / "meshes", force=True)
    return {"urdf": urdf.relative_to(ASSETS_DIR).as_posix(), "tips": tips, "collision_hulls": hulls}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="robots/rp_hand", help="vendor RP Hand folder (assets-relative)")
    p.add_argument("--dst", default="robots/rp_hand_emr", help="output folder (assets-relative)")
    args = p.parse_args()
    src, dst = ASSETS_DIR / args.src, ASSETS_DIR / args.dst
    info = {side: derive(side, src, dst) for side in ("right", "left")}
    (dst / "SOURCE.txt").write_text(
        f"Derived by scripts/setup/derive_rp_hand.py from {args.src} (Roboparty/rp_dexhand DH116S): "
        "the vendor URDFs with relative mesh paths, fixed fingertip links <finger>_tip_{R,L} and DIP links "
        "<finger>_dip_{R,L} (index..pinky), and "
        "watertight convex-hull collision meshes (collision/; 5 mm z-slab union for base_link); "
        "meshes/ links to the vendor meshes.\n" + json.dumps(info, indent=1) + "\n",
        encoding="utf-8",
    )
    for side, d in info.items():
        print(side, d["urdf"], {f: t["xyz_m"] for f, t in d["tips"].items()})


if __name__ == "__main__":
    main()
