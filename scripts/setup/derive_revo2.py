"""Derive robots/brainco_revo2_emr from the vendor BrainCo Revo2 URDFs (robots/brainco_revo2).

Each revo2_<side>_hand_emr.urdf is the vendor URDF with mesh URIs relative to its folder (meshes/ links to the
vendor meshes), the DIP links <side>_<finger>_dip_site (index..pinky) and the thumb IP link <side>_thumb_ip_site
on the chords of the fused distal links, and watertight convex collision shells (collision/) of every mesh a link
names: the thenar cover and the thumb's outer shell are visual meshes only in the vendor URDF, but they are the
hand's surface. The palm is a union of 5 mm z-slab hulls. Kinematics, limits, mimic laws and the vendor fingertip
frames <side>_<finger>_tip_link are unchanged.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from extreme_motion_retargeting._platform import link_or_copy
from extreme_motion_retargeting.paths import ASSETS_DIR

_spec = importlib.util.spec_from_file_location(
    "emr_setup_urdf_derive", Path(__file__).resolve().parent / "_urdf_derive.py"
)
_ud = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ud)
convex_shell, fixed_link_xml, load_mesh, slab_union = (
    _ud.convex_shell,
    _ud.fixed_link_xml,
    _ud.load_mesh,
    _ud.slab_union,
)

FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
PACKAGE, PALM_SLAB_M, DIP_FRACTION, THUMB_IP_FRACTION = "package://revo2_description/", 0.005, 0.48, 0.44


def derive(side: str, src: Path, dst: Path) -> dict:
    import trimesh

    text = (src / "urdf" / f"revo2_{side}_hand.urdf").read_text(encoding="utf-8")
    if PACKAGE not in text:
        raise ValueError(f"revo2_{side}_hand.urdf: expected mesh URIs under {PACKAGE}")
    text, palm = text.replace(PACKAGE, ""), f"{side}_base_link"
    root = ET.fromstring(text)
    links, joints = (
        {lk.get("name"): lk for lk in root.findall("link")},
        {j.find("child").get("link"): j for j in root.findall("joint")},
    )
    (dst / "collision").mkdir(parents=True, exist_ok=True)
    sites, extra, hulls = {}, [], {}
    for finger in FINGERS:
        distal, tip = f"{side}_{finger}_distal_link", joints.get(f"{side}_{finger}_tip_link")
        if tip is None or tip.find("parent").get("link") != distal:
            raise ValueError(f"revo2_{side}_hand.urdf: no fingertip frame on {distal}")
        site, frac = ("ip", THUMB_IP_FRACTION) if finger == "thumb" else ("dip", DIP_FRACTION)
        xyz = [frac * float(v) for v in tip.find("origin").get("xyz").split()]
        sites[f"{side}_{finger}_{site}_site"] = {"parent": distal, "xyz_m": [round(v, 6) for v in xyz]}
        extra.append(fixed_link_xml(f"{side}_{finger}_{site}_site", distal, xyz))
    for name, link in links.items():
        if link.find("collision") is None:
            continue
        elements = link.findall("visual") + link.findall("collision")
        if any(
            (o := e.find("origin")) is not None and (o.get("xyz", "0 0 0"), o.get("rpy", "0 0 0")) != ("0 0 0", "0 0 0")
            for e in elements
        ):
            raise ValueError(f"{name}: expected identity visual and collision origins")
        files = sorted({m.get("filename") for e in elements for m in e.iter("mesh")})
        mesh = trimesh.util.concatenate([load_mesh(src / f) for f in files])
        hull = slab_union(mesh, axis=2, slab=PALM_SLAB_M, use_shell=True) if name == palm else convex_shell(mesh)
        if not hull.is_watertight:
            raise ValueError(f"{name}: collision shell is not watertight")
        hull.export(dst / "collision" / f"{name}.stl")
        hulls[name] = {
            "meshes": [Path(f).name for f in files],
            "faces": int(len(hull.faces)),
            "kind": "z-slab union" if name == palm else "convex hull",
        }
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
    if (n_coll := len(re.findall(r'<collision>.*?filename="collision/', out, flags=re.S))) != len(hulls):
        raise ValueError(f"revo2_{side}_hand: replaced {n_coll} of {len(hulls)} collision meshes")
    urdf = dst / f"revo2_{side}_hand_emr.urdf"
    urdf.write_text(re.sub(r"</robot>\s*$", "".join(extra) + "</robot>\n", out), encoding="utf-8")
    link_or_copy(src / "meshes", dst / "meshes", force=True)
    return {"urdf": urdf.relative_to(ASSETS_DIR).as_posix(), "sites": sites, "collision": hulls}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", default="robots/brainco_revo2", help="vendor Revo2 folder (assets-relative)")
    p.add_argument("--dst", default="robots/brainco_revo2_emr", help="output folder (assets-relative)")
    args = p.parse_args(argv)
    src, dst = ASSETS_DIR / args.src, ASSETS_DIR / args.dst
    if not (src / "urdf").is_dir():
        raise SystemExit(f"{args.src} not found: run scripts/setup/fetch_assets.py --groups brainco_revo2")
    info = {side: derive(side, src, dst) for side in ("right", "left")}
    (dst / "SOURCE.txt").write_text(
        f"Derived by scripts/setup/derive_revo2.py from {args.src} (BrainCoTech/revo2_description, Apache-2.0): the "
        "vendor URDFs with relative mesh paths, DIP links <side>_<finger>_dip_site (index..pinky) and the thumb IP "
        "link <side>_thumb_ip_site, and watertight convex collision shells of every mesh a link names (collision/; 5 "
        "mm z-slab union for the palm); meshes/ links to the vendor meshes.\n" + json.dumps(info, indent=1) + "\n",
        encoding="utf-8",
    )
    for side, d in info.items():
        print(side, d["urdf"], {k: v["faces"] for k, v in d["collision"].items()})


if __name__ == "__main__":
    main()
