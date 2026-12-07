"""Derive EMR's LinkerBot Linker Hand L20 / O6 URDFs: clean collision shells and fingertip frames.

The Linker Hand URDFs of linker-bot/linkerhand-urdf (``<assets>/robots/linker_hand_{l20,o6}/{right,left}``)
have no frame at the fingertips (needed by the dexterous task's tip keypoints, the Eq. 8 thumb map
and the keypoint consumers), and their collision geometry is either the visual CAD export (L20: the
same STL as the visual, with internal parts; 25 to 75% of each link's area lies more than 1.5 mm
inside its convex hull) or a decimated hull (O6). EMR samples the collision surfaces for the pads,
their palmar faces and the hand-object penetration, so this writes
``<assets>/robots/linker_hand_{l20,o6}_emr/{right,left}/linkerhand_{l20,o6}_{side}_emr.urdf`` with:

* **Kinematics and mimic coupling unchanged.** L20: 16 actuated joints (per finger an MCP roll, an
  MCP pitch and a PIP; the thumb's CMC yaw, roll, pitch and its MCP) and 5 linear ``<mimic>``
  followers (each DIP follows its PIP by 0.8917, the thumb's DIP / IP its MCP by 1.1619). O6: 6
  actuated joints (thumb CMC yaw and pitch, the four MCP pitches) and 5 linear ``<mimic>`` followers
  (the thumb IP follows the CMC pitch by 1.86, each finger's distal joint its MCP by 0.89; the same
  laws as the equality constraints of the vendor MJCF in linker-bot/linker-sim-assets ``hands/o6``).
* **Fingertip frames**: one fixed link per finger, ``<finger>_tip`` (O6: ``{rh,lh}_<finger>_tip``),
  on the distal link at the mean of its visual-mesh vertices within 2 mm of the far end along the
  link's ``+z`` axis (the axis every Linker Hand phalanx extends along).
* **DIP / IP frames (O6)**: each O6 finger is two rigid links, the proximal phalanx and one link from
  the PIP (the vendor's ``<finger>_dip`` joint, 36.6 mm from the MCP) to the fingertip, like the RP
  Hand. A fixed link ``{rh,lh}_<finger>_dip_site`` on the distal link marks where a human DIP would
  sit, on the chord from the PIP (the link origin) to the fingertip frame at ``DIP_FRACTION`` of its
  length, for the 21-keypoint consumers (keypoints + object mesh mode, teleoperation, keypoint
  metrics). The O6 thumb is built the same way: its metacarpal link (CMC pitch -> the vendor's
  ``thumb_ip`` joint, 45.5 mm) is the human metacarpal and its distal link the human proximal and
  distal phalanges as one link, so ``{rh,lh}_thumb_ip_site`` marks the human IP on that link's chord
  at ``THUMB_IP_FRACTION``.
* **Wrist frame (L20)**: the L20's palm link includes a 33 mm forearm stub (a 32 mm radius cylinder
  along ``+z``) and its origin is the bottom of that stub, 162 mm below the middle MCP (a human
  wrist: 95 mm). A fixed link ``wrist_site`` on the palm link at the top of the stub, where the palm
  housing starts (``L20_WRIST_Z`` along ``+z``), is the wrist keypoint of the 21-keypoint consumers;
  the root, and so every output wrist pose, stays the vendor's ``base_link`` / ``hand_base_link``.
* **Collision shells**: ``meshes`` is a relative symlink to the vendor ``meshes`` folder (on Windows
  without the symlink privilege a junction, else a copy), so the visual mesh paths stay as they are;
  each finger and thumb link's collision mesh is the watertight convex hull of its visual mesh
  (``collision/<link>.stl``, meters), and the palm's (``base_link`` / ``hand_base_link`` /
  ``{rh,lh}_hand_base_link``, whose thumb housing and palmar step a single hull fills by up to 22 mm)
  is the manifold union of the convex hulls of 5 mm slabs along ``+z`` (the finger direction), each
  from the vertices and dense surface samples in the slab +-1 mm, as in ``derive_rp_hand.py``.

Deterministic; rerun after the vendor assets change::

    uv run python scripts/setup/derive_linker_hand.py                # both hands
    uv run python scripts/setup/derive_linker_hand.py --models o6    # one
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from extreme_motion_retargeting._platform import link_or_copy
from extreme_motion_retargeting.paths import ASSETS_DIR

FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
TIP_BAND_M = 0.002
PALM_SLAB_M = 0.005
# Share of the middle phalanx in the PIP -> fingertip chord of the MANO mean hand (index 0.465,
# middle 0.469, ring 0.490, pinky 0.486), as in derive_rp_hand.py.
DIP_FRACTION = 0.48
# The same share for the thumb (MCP -> IP of the MCP -> tip chord; MANO mean hand: 27.1 / 62.2 mm).
THUMB_IP_FRACTION = 0.44
# Top of the L20's forearm stub along the palm link's +z (its radius grows past 32 mm above it).
L20_WRIST_Z = 0.034


@dataclass(frozen=True)
class Model:
    src: str  # vendor folder (assets-relative), as fetched by fetch_assets.py
    dst: str  # output folder (assets-relative)
    stem: str  # URDF file stem: <stem>_<side>.urdf
    palm: tuple[str, str]  # palm link (right, left)
    prefix: tuple[str, str]  # link-name prefix (right, left)
    fused: bool  # fingers whose PIP drives one link to the fingertip (DIP frames written)
    wrist_z: float | None = None  # wrist frame on the palm link at (0, 0, wrist_z), if any


MODELS: dict[str, Model] = {
    "l20": Model("robots/linker_hand_l20", "robots/linker_hand_l20_emr", "linkerhand_l20",
                 ("base_link", "hand_base_link"), ("", ""), fused=False, wrist_z=L20_WRIST_Z),
    "o6": Model("robots/linker_hand_o6", "robots/linker_hand_o6_emr", "linkerhand_o6",
                ("rh_hand_base_link", "lh_hand_base_link"), ("rh_", "lh_"), fused=True),
}


def tip_offset(mesh: trimesh.Trimesh) -> np.ndarray:
    v = np.asarray(mesh.vertices, np.float64)
    return v[v[:, 2] > v[:, 2].max() - TIP_BAND_M].mean(0)


def convex_shell(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Watertight convex hull of ``mesh``'s vertices; near-duplicate CAD vertices (some L20 links) can leave
    qhull's hull open, so they are merged on a 0.1 um, then a 1 um grid if needed."""
    hull = mesh.convex_hull
    v = np.asarray(mesh.vertices, np.float64)
    for decimals in (7, 6):
        if hull.is_watertight:
            break
        hull = trimesh.convex.convex_hull(np.unique(np.round(v, decimals), axis=0))
    return hull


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
            h = convex_shell(trimesh.PointCloud(v[s]))
            if h.is_volume:
                parts.append(h)
    out = trimesh.boolean.union(parts, engine="manifold")
    if not out.is_watertight:
        raise ValueError("palm slab union is not watertight")
    return out


def _visual_mesh(urdf_dir: Path, link: ET.Element) -> trimesh.Trimesh:
    files = [m.get("filename") for v in link.findall("visual") for m in v.iter("mesh")]
    if len(files) != 1:
        raise ValueError(f"link {link.get('name')}: expected one visual mesh, got {files}")
    return trimesh.load(urdf_dir / files[0], force="mesh")


def derive(model: str, side: str, assets: Path = ASSETS_DIR) -> dict:
    m = MODELS[model]
    k = 0 if side == "right" else 1
    palm, prefix = m.palm[k], m.prefix[k]
    src = assets / m.src / side
    dst = assets / m.dst / side
    dst.mkdir(parents=True, exist_ok=True)
    text = (src / f"{m.stem}_{side}.urdf").read_text(encoding="utf-8")
    root = ET.fromstring(text)
    links = {link.get("name"): link for link in root.findall("link")}
    if palm not in links:
        raise ValueError(f"{m.stem}_{side}.urdf: no palm link {palm}")

    tips, extra = {}, []
    for finger in FINGERS:
        distal = f"{prefix}{finger}_distal"
        if distal not in links:
            raise ValueError(f"{m.stem}_{side}.urdf: no link {distal}")
        xyz = tip_offset(_visual_mesh(src, links[distal]))
        tips[finger] = {"parent": distal, "xyz_m": [round(float(x), 6) for x in xyz]}
        frames = [(f"{prefix}{finger}_tip", xyz)]
        if m.fused:  # the distal link's origin is the PIP (the thumb's: the MCP)
            site, frac = ("ip", THUMB_IP_FRACTION) if finger == "thumb" else ("dip", DIP_FRACTION)
            tips[finger][f"{site}_xyz_m"] = [round(float(x), 6) for x in frac * xyz]
            frames.append((f"{prefix}{finger}_{site}_site", frac * xyz))
        for name, p in frames:
            extra.append(
                f'  <link name="{name}"/>\n'
                f'  <joint name="{name}_fix" type="fixed">\n'
                f'    <origin xyz="{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" rpy="0 0 0"/>\n'
                f'    <parent link="{distal}"/>\n'
                f'    <child link="{name}"/>\n'
                f'  </joint>\n'
            )

    wrist = None
    if m.wrist_z is not None:
        wrist = {"name": f"{prefix}wrist_site", "parent": palm, "xyz_m": [0.0, 0.0, m.wrist_z]}
        extra.append(
            f'  <link name="{wrist["name"]}"/>\n'
            f'  <joint name="{wrist["name"]}_fix" type="fixed">\n'
            f'    <origin xyz="0 0 {m.wrist_z:.6f}" rpy="0 0 0"/>\n'
            f'    <parent link="{palm}"/>\n'
            f'    <child link="{wrist["name"]}"/>\n'
            f'  </joint>\n'
        )

    # Collision: one shell per link with a collision element, written once and referenced by name.
    (dst / "collision").mkdir(parents=True, exist_ok=True)
    hulls = {}
    for name, link in links.items():
        if link.find("collision") is None:
            continue
        mesh = _visual_mesh(src, link)
        hull = slab_union(mesh) if name == palm else convex_shell(mesh)
        if not hull.is_watertight:
            raise ValueError(f"{name}: collision shell is not watertight")
        hull.export(dst / "collision" / f"{name}.stl")
        hulls[name] = {"faces": int(len(hull.faces)), "kind": "z-slab union" if name == palm else "convex hull"}

    def collision_mesh(match: re.Match) -> str:
        name = match.group(1)
        body = re.sub(r'(<collision>.*?<mesh\s+filename=")[^"]+(")',
                      lambda c: f"{c.group(1)}collision/{name}.stl{c.group(2)}", match.group(0), flags=re.S)
        return body

    out = re.sub(r'<link\s+name="([^"]+)"\s*>.*?</link>', collision_mesh, text, flags=re.S)
    n_coll = len(re.findall(r'<collision>.*?filename="collision/', out, flags=re.S))
    if n_coll != len(hulls):
        raise ValueError(f"{m.stem}_{side}: replaced {n_coll} of {len(hulls)} collision meshes")
    out = re.sub(r"</robot>\s*$", "".join(extra) + "</robot>\n", out)
    urdf = dst / f"{m.stem}_{side}_emr.urdf"
    urdf.write_text(out, encoding="utf-8")
    link_or_copy(src / "meshes", dst / "meshes", force=True)
    return {"urdf": urdf.relative_to(assets).as_posix(), "tips": tips, "wrist": wrist, "collision": hulls}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    args = p.parse_args(argv)
    for model in args.models:
        m = MODELS[model]
        if not (ASSETS_DIR / m.src).is_dir():
            raise SystemExit(f"{m.src} not found: run scripts/setup/fetch_assets.py --groups linker_hand_{model}")
        info = {side: derive(model, side) for side in ("right", "left")}
        (ASSETS_DIR / m.dst / "SOURCE.txt").write_text(
            f"Derived by scripts/setup/derive_linker_hand.py from {m.src} (linker-bot/linkerhand-urdf, Apache-2.0): "
            "the vendor URDFs with fixed fingertip links <finger>_tip"
            + (", DIP links <finger>_dip_site (index..pinky) and the thumb IP link thumb_ip_site" if m.fused else "")
            + (", a wrist link wrist_site at the top of the forearm stub" if m.wrist_z is not None else "")
            + ", convex-hull collision meshes (collision/; 5 mm z-slab union for the palm); meshes/ links to the "
            "vendor meshes.\n" + json.dumps(info, indent=1) + "\n",
            encoding="utf-8",
        )
        for side, d in info.items():
            print(side, d["urdf"], {f: t["xyz_m"] for f, t in d["tips"].items()})


if __name__ == "__main__":
    main()
