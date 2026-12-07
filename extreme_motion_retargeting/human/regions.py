"""Semantic hand regions and keypoint tables (Sec. 3.1, Fig. 11, App. D).

The vocabulary has 18 regions: three per finger (proximal, middle, distal) for the five
fingers, plus ``palm``, ``upper_palm`` and ``pinky_base``. Region order is finger-major,
so ``REGIONS[3 * k + s]`` is segment ``s`` of finger ``k`` and the palm-type regions come
last.

Keypoints follow the MANO / OpenPose 21-point order::

    0 wrist
    thumb   1 CMC, 2 MCP, 3 IP,  4 TIP
    index   5 MCP, 6 PIP, 7 DIP, 8 TIP
    middle  9 MCP, 10 PIP, 11 DIP, 12 TIP
    ring    13 MCP, 14 PIP, 15 DIP, 16 TIP
    pinky   17 MCP, 18 PIP, 19 DIP, 20 TIP
"""

from __future__ import annotations

FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
SEGMENTS: tuple[str, ...] = ("proximal", "middle", "distal")
FINGER_REGIONS: tuple[str, ...] = tuple(f"{f}_{s}" for f in FINGERS for s in SEGMENTS)
PALM_REGIONS: tuple[str, ...] = ("palm", "upper_palm", "pinky_base")
REGIONS: tuple[str, ...] = FINGER_REGIONS + PALM_REGIONS
REGION_INDEX: dict[str, int] = {name: i for i, name in enumerate(REGIONS)}
NUM_REGIONS: int = len(REGIONS)
NUM_FINGERS: int = len(FINGERS)

NUM_KEYPOINTS: int = 21
WRIST: int = 0
# FINGER_KEYPOINTS[finger] = the 4 keypoints of that finger from base to tip.
FINGER_KEYPOINTS: dict[str, tuple[int, int, int, int]] = {
    f: (1 + 4 * k, 2 + 4 * k, 3 + 4 * k, 4 + 4 * k) for k, f in enumerate(FINGERS)
}
TIP_KEYPOINTS: tuple[int, ...] = tuple(FINGER_KEYPOINTS[f][3] for f in FINGERS)
INDEX_MCP: int = FINGER_KEYPOINTS["index"][0]
MIDDLE_MCP: int = FINGER_KEYPOINTS["middle"][0]
RING_MCP: int = FINGER_KEYPOINTS["ring"][0]
PINKY_MCP: int = FINGER_KEYPOINTS["pinky"][0]
KNUCKLE_KEYPOINTS: tuple[int, ...] = (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

_JOINT_NAMES: dict[str, tuple[str, str, str, str]] = {
    "thumb": ("cmc", "mcp", "ip", "tip"),
    **{f: ("mcp", "pip", "dip", "tip") for f in FINGERS[1:]},
}
KEYPOINT_NAMES: tuple[str, ...] = ("wrist",) + tuple(
    f"{f}_{j}" for f in FINGERS for j in _JOINT_NAMES[f]
)

# Hand bones (App. C): for every finger the palm segment wrist -> base keypoint followed by
# the three phalanx bones. BONES[4 * k + b] is bone b of finger k (b = 0 is the palm segment).
BONES: tuple[tuple[int, int], ...] = tuple(
    pair
    for f in FINGERS
    for pair in zip((WRIST,) + FINGER_KEYPOINTS[f][:3], FINGER_KEYPOINTS[f], strict=True)
)

# Bounding keypoints (j0, j1) of each region, used for the fractional position u_f of Eq. 2.
# Finger regions: the joints bounding the segment (e.g. DIP -> TIP for the distal region;
# thumb proximal = CMC -> MCP, middle = MCP -> IP, distal = IP -> TIP).
# ASSUMPTION: palm-type regions use the metacarpal line of the robot body that receives them
# (App. D): "palm" and "upper_palm" both map to the robot palm body and share the wrist ->
# middle MCP axis (the upper palm then sits at u close to 1); "pinky_base" maps to the pinky
# metacarpal body and uses wrist -> pinky MCP.
_REGION_BOUNDS: dict[str, tuple[int, int]] = {
    **{
        f"{f}_{s}": (FINGER_KEYPOINTS[f][i], FINGER_KEYPOINTS[f][i + 1])
        for f in FINGERS
        for i, s in enumerate(SEGMENTS)
    },
    "palm": (WRIST, MIDDLE_MCP),
    "upper_palm": (WRIST, MIDDLE_MCP),
    "pinky_base": (WRIST, PINKY_MCP),
}
REGION_BOUNDS: tuple[tuple[int, int], ...] = tuple(_REGION_BOUNDS[r] for r in REGIONS)


def region_index(region: str | int) -> int:
    """Index of ``region`` in :data:`REGIONS` (accepts a name or an index)."""
    if isinstance(region, str):
        try:
            return REGION_INDEX[region]
        except KeyError as exc:
            raise KeyError(f"unknown region {region!r}; expected one of {REGIONS}") from exc
    idx = int(region)
    if not 0 <= idx < NUM_REGIONS:
        raise IndexError(f"region index {idx} out of range [0, {NUM_REGIONS})")
    return idx


def finger_index(finger: str | int) -> int:
    """Index of ``finger`` in :data:`FINGERS` (accepts a name or an index)."""
    if isinstance(finger, str):
        if finger not in FINGERS:
            raise KeyError(f"unknown finger {finger!r}; expected one of {FINGERS}")
        return FINGERS.index(finger)
    idx = int(finger)
    if not 0 <= idx < NUM_FINGERS:
        raise IndexError(f"finger index {idx} out of range [0, {NUM_FINGERS})")
    return idx


def region_bounding_keypoints(region: str | int) -> tuple[int, int]:
    """Keypoints ``(j0, j1)`` bounding ``region`` (Eq. 2: u_f is measured along j0 -> j1)."""
    return REGION_BOUNDS[region_index(region)]


def finger_region(finger: str | int, segment: str | int) -> str:
    """Region name of ``segment`` (name or 0..2) of ``finger`` (name or 0..4)."""
    seg = SEGMENTS.index(segment) if isinstance(segment, str) else int(segment)
    return FINGER_REGIONS[3 * finger_index(finger) + seg]


def distal_region(finger: str | int) -> str:
    """Distal (fingertip) region of ``finger``."""
    return finger_region(finger, "distal")


def region_finger(region: str | int) -> str | None:
    """Finger owning ``region``, or ``None`` for the palm-type regions."""
    idx = region_index(region)
    return FINGERS[idx // 3] if idx < len(FINGER_REGIONS) else None


def region_segment(region: str | int) -> str | None:
    """Segment name of ``region``, or ``None`` for the palm-type regions."""
    idx = region_index(region)
    return SEGMENTS[idx % 3] if idx < len(FINGER_REGIONS) else None


def is_finger_region(region: str | int) -> bool:
    """True for the 15 finger regions."""
    return region_index(region) < len(FINGER_REGIONS)
