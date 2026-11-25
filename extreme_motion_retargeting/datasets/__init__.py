"""Loaders of public demonstration datasets (GRAB, ...).

The datasets themselves are licensed and never bundled; every loader takes its root
directory as an argument or from an environment variable, and stores only paths relative to
that root.
"""

from extreme_motion_retargeting.datasets.grab import (
    GRAB_DIR_ENV,
    GRAB_SOURCE_FPS,
    GrabEpisode,
    list_sequences,
    load_grab_body,
    load_grab_sequence,
    read_grab_body,
    read_manifest,
    resolve_grab_root,
    select_clips,
    sequence_stats,
    write_manifest,
)

__all__ = [
    "GRAB_DIR_ENV",
    "GRAB_SOURCE_FPS",
    "GrabEpisode",
    "list_sequences",
    "load_grab_body",
    "load_grab_sequence",
    "read_grab_body",
    "read_manifest",
    "resolve_grab_root",
    "select_clips",
    "sequence_stats",
    "write_manifest",
]
