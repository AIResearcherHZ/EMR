"""Derive EMR's LinkerBot Linker Hand L20 / O6 URDFs: clean collision shells and fingertip frames."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from extreme_motion_retargeting._platform import link_or_copy
from extreme_motion_retargeting.paths import ASSETS_DIR

_spec = importlib.util.spec_from_file_location(
    "emr_setup_urdf_derive", Path(__file__).resolve().parent / "_urdf_derive.py"
)
_ud = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ud)
convex_shell, fixed_link_xml, load_mesh, slab_union, tip_offset_vertices = (
    _ud.convex_shell,
    _ud.fixed_link_xml,
    _ud.load_mesh,
    _ud.slab_union,
    _ud.tip_offset_vertices,
)

FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
TIP_BAND_M, PALM_SLAB_M, DIP_FRACTION, THUMB_IP_FRACTION, L20_WRIST_Z = 0.002, 0.005, 0.48, 0.44, 0.034


@dataclass(frozen=True)
class Model:
    src: str
    dst: str
    stem: str
    palm: tuple[str, str]
    prefix: tuple[str, str]
    fused: bool
    wrist_z: float | None = None


MODELS: dict[str, Model] = {
    "l20": Model(
        "robots/linker_hand_l20",
        "robots/linker_hand_l20_emr",
        "linkerhand_l20",
        ("base_link", "hand_base_link"),
        ("", ""),
        fused=False,
        wrist_z=L20_WRIST_Z,
    ),
    "o6": Model(
        "robots/linker_hand_o6",
        "robots/linker_hand_o6_emr",
        "linkerhand_o6",
        ("rh_hand_base_link", "lh_hand_base_link"),
        ("rh_", "lh_"),
        fused=True,
    ),
}


def _visual_mesh(urdf_dir: Path, link: ET.Element):
    files = [m.get("filename") for v in link.findall("visual") for m in v.iter("mesh")]
    if len(files) != 1:
        raise ValueError(f"link {link.get('name')}: expected one visual mesh, got {files}")
    return load_mesh(urdf_dir / files[0])


def derive(model: str, side: str, assets: Path = ASSETS_DIR) -> dict:
    m, k = MODELS[model], (0 if side == "right" else 1)
    palm, prefix, src, dst = m.palm[k], m.prefix[k], assets / m.src / side, assets / m.dst / side
    (dst / "collision").mkdir(parents=True, exist_ok=True)
    text = (src / f"{m.stem}_{side}.urdf").read_text(encoding="utf-8")
    links = {link.get("name"): link for link in ET.fromstring(text).findall("link")}
    if palm not in links:
        raise ValueError(f"{m.stem}_{side}.urdf: no palm link {palm}")
    tips, extra, hulls = {}, [], {}
    for finger in FINGERS:
        distal = f"{prefix}{finger}_distal"
        if distal not in links:
            raise ValueError(f"{m.stem}_{side}.urdf: no link {distal}")
        xyz = tip_offset_vertices(_visual_mesh(src, links[distal]).vertices, axis=2, band_m=TIP_BAND_M)
        tips[finger] = {"parent": distal, "xyz_m": [round(float(x), 6) for x in xyz]}
        extra.append(fixed_link_xml(f"{prefix}{finger}_tip", distal, xyz))
        if m.fused:
            site, frac = ("ip", THUMB_IP_FRACTION) if finger == "thumb" else ("dip", DIP_FRACTION)
            tips[finger][f"{site}_xyz_m"] = [round(float(x), 6) for x in frac * xyz]
            extra.append(fixed_link_xml(f"{prefix}{finger}_{site}_site", distal, frac * xyz))
    wrist = None
    if m.wrist_z is not None:
        wrist = {"name": f"{prefix}wrist_site", "parent": palm, "xyz_m": [0.0, 0.0, m.wrist_z]}
        extra.append(fixed_link_xml(wrist["name"], palm, (0.0, 0.0, m.wrist_z)))
    for name, link in links.items():
        if link.find("collision") is not None:
            mesh = _visual_mesh(src, link)
            hull = slab_union(mesh, axis=2, slab=PALM_SLAB_M, use_shell=True) if name == palm else convex_shell(mesh)
            if not hull.is_watertight:
                raise ValueError(f"{name}: collision shell is not watertight")
            hull.export(dst / "collision" / f"{name}.stl")
            hulls[name] = {"faces": int(len(hull.faces)), "kind": "z-slab union" if name == palm else "convex hull"}
    out = re.sub(
        r'<link\s+name="([^"]+)"\s*>.*?</link>',
        lambda match: re.sub(
            r'(<collision>.*?<mesh\s+filename=")[^"]+(")',
            lambda c: f"{c.group(1)}collision/{match.group(1)}.stl{c.group(2)}",
            match.group(0),
            flags=re.S,
        ),
        text,
        flags=re.S,
    )
    if (n_coll := len(re.findall(r'<collision>.*?filename="collision/', out, flags=re.S))) != len(hulls):
        raise ValueError(f"{m.stem}_{side}: replaced {n_coll} of {len(hulls)} collision meshes")
    urdf = dst / f"{m.stem}_{side}_emr.urdf"
    urdf.write_text(re.sub(r"</robot>\s*$", "".join(extra) + "</robot>\n", out), encoding="utf-8")
    link_or_copy(src / "meshes", dst / "meshes", force=True)
    return {"urdf": urdf.relative_to(assets).as_posix(), "tips": tips, "wrist": wrist, "collision": hulls}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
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
            + ", convex-hull collision meshes (collision/; 5 mm z-slab union for the palm); "
            "meshes/ links to the vendor meshes.\n" + json.dumps(info, indent=1) + "\n",
            encoding="utf-8",
        )
        for side, d in info.items():
            print(side, d["urdf"], {f: t["xyz_m"] for f, t in d["tips"].items()})


if __name__ == "__main__":
    main()
