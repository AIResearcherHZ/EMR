"""Derive EMR's RoboParty RP Hand (DH116S) URDFs: clean collision shells and fingertip frames."""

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

FINGER_DISTAL: dict[str, tuple[str, str]] = {
    "thumb": ("finger13_link", "finger14_link"),
    "index": ("finger22_link", "finger23_link"),
    "middle": ("finger32_link", "finger33_link"),
    "ring": ("finger42_link", "finger43_link"),
    "pinky": ("finger52_link", "finger53_link"),
}
TIP_BAND_M, PALM_SLAB_M, DIP_FRACTION = 0.002, 0.005, 0.48


def tip_offset(meshes_dir: Path, distal_link: str, pad_link: str):
    import numpy as np

    return tip_offset_vertices(
        np.concatenate(
            [np.asarray(load_mesh(meshes_dir / f"{lk}.STL").vertices, np.float64) for lk in (distal_link, pad_link)],
            axis=0,
        ),
        axis=2,
        band_m=TIP_BAND_M,
    )


def derive(side: str, src_root: Path, dst_root: Path) -> dict:
    s = side[0].upper()
    pkg = f"DH116S-{s}000-A1"
    src, dst, pkg_prefix = src_root / pkg, dst_root / pkg, f"package://{pkg}/"
    (dst / "collision").mkdir(parents=True, exist_ok=True)
    text = (src / "urdf" / f"{pkg}.urdf").read_text(encoding="utf-8")
    if pkg_prefix not in text:
        raise ValueError(f"{pkg}.urdf: expected mesh URIs under {pkg_prefix}")
    text, tips, extra, hulls = text.replace(pkg_prefix, ""), {}, [], {}
    for finger, (distal_link, pad_link) in FINGER_DISTAL.items():
        if f'name="{distal_link}"' not in text:
            raise ValueError(f"{pkg}: no link {distal_link}")
        xyz = tip_offset(src / "meshes", distal_link, pad_link)
        tips[finger] = {"parent": distal_link, "xyz_m": [round(float(x), 6) for x in xyz]}
        extra.append(fixed_link_xml(f"{finger}_tip_{s}", distal_link, xyz))
        if finger != "thumb":
            tips[finger]["dip_xyz_m"] = [round(float(x), 6) for x in DIP_FRACTION * xyz]
            extra.append(fixed_link_xml(f"{finger}_dip_{s}", distal_link, DIP_FRACTION * xyz))
    n_vendor = text.count("<collision>")

    def collision_hull(m: re.Match) -> str:
        name = m.group(2)
        if name not in hulls:
            mesh = load_mesh(src / "meshes" / name)
            hull = slab_union(mesh, axis=2, slab=PALM_SLAB_M) if name.startswith("base_link") else mesh.convex_hull
            hull.export(dst / "collision" / (Path(name).stem + ".stl"))
            vol_ratio = float(mesh.volume / hull.volume) if mesh.is_watertight and hull.volume > 0 else None
            hulls[name] = {
                "faces": int(len(hull.faces)),
                "volume_ratio": None if vol_ratio is None else round(vol_ratio, 3),
            }
        return f'{m.group(1)}<mesh filename="collision/{Path(name).stem}.stl" />'

    out = re.sub(
        r'(<collision>\s*<origin[^>]*/>\s*<geometry>\s*)<mesh\s+filename="meshes/([^"]+)"\s*/>',
        collision_hull,
        re.sub(r"</robot>\s*$", "".join(extra) + "</robot>\n", text),
    )
    if len(hulls) != n_vendor:
        raise ValueError(f"{pkg}: replaced {len(hulls)} of {n_vendor} collision meshes")
    urdf = dst / f"rp_hand_{side}_emr.urdf"
    urdf.write_text(out, encoding="utf-8")
    link_or_copy(src / "meshes", dst / "meshes", force=True)
    return {"urdf": urdf.relative_to(ASSETS_DIR).as_posix(), "tips": tips, "collision_hulls": hulls}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", default="robots/rp_hand", help="vendor RP Hand folder (assets-relative)")
    p.add_argument("--dst", default="robots/rp_hand_emr", help="output folder (assets-relative)")
    args = p.parse_args()
    src, dst = ASSETS_DIR / args.src, ASSETS_DIR / args.dst
    info = {side: derive(side, src, dst) for side in ("right", "left")}
    (dst / "SOURCE.txt").write_text(
        f"Derived by scripts/setup/derive_rp_hand.py from {args.src} (Roboparty/rp_dexhand DH116S): the vendor URDFs "
        f"with relative mesh paths, fixed fingertip links <finger>_tip_{{R,L}} and DIP links <finger>_dip_{{R,L}} "
        "(index..pinky), and watertight convex-hull collision meshes (collision/; 5 mm z-slab union for base_link); "
        "meshes/ links to the vendor meshes.\n" + json.dumps(info, indent=1) + "\n",
        encoding="utf-8",
    )
    for side, d in info.items():
        print(side, d["urdf"], {f: t["xyz_m"] for f, t in d["tips"].items()})


if __name__ == "__main__":
    main()
