"""Path roots: :func:`relative_to_root` with folders that link elsewhere (as the data and outputs
folders that link to network storage)."""

from __future__ import annotations

import os

import pytest

from extreme_motion_retargeting.paths import relative_to_root


@pytest.fixture
def linked_root(tmp_path):
    """``root/`` with ``root/link`` -> ``elsewhere/sub`` and a plain folder ``root/plain``."""
    root, sub = tmp_path / "root", tmp_path / "elsewhere" / "sub"
    (root / "plain").mkdir(parents=True)
    sub.mkdir(parents=True)
    os.symlink(sub, root / "link", target_is_directory=True)
    for f in (sub / "x.npz", tmp_path / "elsewhere" / "y.npz", root / "y.npz", root / "plain" / "z.npz"):
        f.touch()
    return root


def test_file_through_linked_folder_stays_inside(linked_root):
    assert relative_to_root(linked_root / "link" / "x.npz", linked_root) == "link/x.npz"
    assert relative_to_root(linked_root / "plain" / ".." / "y.npz", linked_root) == "y.npz"
    assert relative_to_root(linked_root / "plain" / "z.npz", linked_root / "plain") == "z.npz"


def test_dotdot_after_linked_folder_follows_the_link(linked_root):
    # root/link/.. is elsewhere/, not root/: elsewhere/y.npz lies outside the root
    assert relative_to_root(linked_root / "link" / ".." / "y.npz", linked_root) is None
    # the same with the root spelled through the link: it is elsewhere/
    assert relative_to_root(linked_root / "link" / "x.npz", linked_root / "link" / "..") == "sub/x.npz"
    assert relative_to_root(linked_root / "y.npz", linked_root / "link" / "..") is None


def test_outside_root(linked_root, tmp_path):
    assert relative_to_root(tmp_path / "elsewhere" / "y.npz", linked_root) is None
