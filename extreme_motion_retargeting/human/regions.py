"""Semantic hand regions and keypoint tables (Sec. 3.1, Fig. 11, App. D)."""

from __future__ import annotations

FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
SEGMENTS: tuple[str, ...] = ("proximal", "middle", "distal")
FINGER_REGIONS: tuple[str, ...] = tuple(f"{f}_{s}" for f in FINGERS for s in SEGMENTS)
PALM_REGIONS: tuple[str, ...] = ("palm", "upper_palm", "pinky_base")
REGIONS: tuple[str, ...] = FINGER_REGIONS + PALM_REGIONS
REGION_INDEX: dict[str, int] = {name: i for i, name in enumerate(REGIONS)}
NUM_REGIONS, NUM_FINGERS, NUM_KEYPOINTS, WRIST = len(REGIONS), len(FINGERS), 21, 0
FINGER_KEYPOINTS: dict[str, tuple[int, int, int, int]] = {
    f: (1 + 4 * k, 2 + 4 * k, 3 + 4 * k, 4 + 4 * k) for k, f in enumerate(FINGERS)
}
TIP_KEYPOINTS: tuple[int, ...] = tuple(FINGER_KEYPOINTS[f][3] for f in FINGERS)
INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = (FINGER_KEYPOINTS[f][0] for f in FINGERS[1:])
KNUCKLE_KEYPOINTS: tuple[int, ...] = (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
_JOINT_NAMES: dict[str, tuple[str, str, str, str]] = {
    "thumb": ("cmc", "mcp", "ip", "tip"),
    **dict.fromkeys(FINGERS[1:], ("mcp", "pip", "dip", "tip")),
}
KEYPOINT_NAMES: tuple[str, ...] = ("wrist",) + tuple(f"{f}_{j}" for f in FINGERS for j in _JOINT_NAMES[f])
BONES: tuple[tuple[int, int], ...] = tuple(
    pair for f in FINGERS for pair in zip((WRIST,) + FINGER_KEYPOINTS[f][:3], FINGER_KEYPOINTS[f], strict=True)
)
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
        if region not in REGION_INDEX:
            raise KeyError(f"unknown region {region!r}; expected one of {REGIONS}")
        return REGION_INDEX[region]
    if not 0 <= (idx := int(region)) < NUM_REGIONS:
        raise IndexError(f"region index {idx} out of range [0, {NUM_REGIONS})")
    return idx


def finger_index(finger: str | int) -> int:
    """Index of ``finger`` in :data:`FINGERS` (accepts a name or an index)."""
    if isinstance(finger, str):
        if finger not in FINGERS:
            raise KeyError(f"unknown finger {finger!r}; expected one of {FINGERS}")
        return FINGERS.index(finger)
    if not 0 <= (idx := int(finger)) < NUM_FINGERS:
        raise IndexError(f"finger index {idx} out of range [0, {NUM_FINGERS})")
    return idx


def region_bounding_keypoints(region: str | int) -> tuple[int, int]:
    """Keypoints ``(j0, j1)`` bounding ``region`` (Eq. 2: u_f is measured along j0 -> j1)."""
    return REGION_BOUNDS[region_index(region)]


def finger_region(finger: str | int, segment: str | int) -> str:
    """Region name of ``segment`` (name or 0..2) of ``finger`` (name or 0..4)."""
    return FINGER_REGIONS[
        3 * finger_index(finger) + (SEGMENTS.index(segment) if isinstance(segment, str) else int(segment))
    ]


def distal_region(finger: str | int) -> str:
    """Distal (fingertip) region of ``finger``."""
    return finger_region(finger, "distal")


def region_finger(region: str | int) -> str | None:
    """Finger owning ``region``, or ``None`` for the palm-type regions."""
    return FINGERS[idx // 3] if (idx := region_index(region)) < len(FINGER_REGIONS) else None


def region_segment(region: str | int) -> str | None:
    """Segment name of ``region``, or ``None`` for the palm-type regions."""
    return SEGMENTS[idx % 3] if (idx := region_index(region)) < len(FINGER_REGIONS) else None


def is_finger_region(region: str | int) -> bool:
    """True for the 15 finger regions."""
    return region_index(region) < len(FINGER_REGIONS)
