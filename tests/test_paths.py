"""Path roots: :func:`relative_to_root` with folders that link elsewhere (as the data and outputs
folders that link to network storage)."""

from __future__ import annotations

import sys

import pytest

from extreme_motion_retargeting._platform import link_or_copy
from extreme_motion_retargeting.paths import check_relative, relative_to_root


@pytest.fixture
def linked_root(tmp_path):
    """``root/`` with ``root/link`` -> ``elsewhere/sub`` (a symlink; on Windows without the symlink
    privilege a directory junction) and a plain folder ``root/plain``. Each file holds the name of its
    folder."""
    root, sub = tmp_path / "root", tmp_path / "elsewhere" / "sub"
    (root / "plain").mkdir(parents=True)
    sub.mkdir(parents=True)
    if link_or_copy(sub, root / "link") == "copy":
        pytest.skip("this Windows file system has neither symlinks nor junctions")
    for f in (sub / "x.npz", tmp_path / "elsewhere" / "y.npz", root / "y.npz", root / "plain" / "z.npz"):
        f.write_text(f.parent.name, encoding="utf-8")
    return root


def test_file_through_linked_folder_stays_inside(linked_root):
    assert relative_to_root(linked_root / "link" / "x.npz", linked_root) == "link/x.npz"
    assert relative_to_root(linked_root / "plain" / ".." / "y.npz", linked_root) == "y.npz"
    assert relative_to_root(linked_root / "plain" / "z.npz", linked_root / "plain") == "z.npz"


def test_dotdot_after_linked_folder_names_the_file_it_opens(linked_root):
    """POSIX follows the link before ``..``: root/link/.. is elsewhere/. Windows drops ``link\\..`` by its
    spelling first: root/link/.. is root/. Either way the answer names the file the path opens."""
    windows = sys.platform == "win32"
    via_link = linked_root / "link" / ".." / "y.npz"
    assert via_link.read_text(encoding="utf-8") == ("root" if windows else "elsewhere")
    assert relative_to_root(via_link, linked_root) == ("y.npz" if windows else None)
    # the same with the root spelled through the link
    assert relative_to_root(linked_root / "link" / "x.npz", linked_root / "link" / "..") == (
        "link/x.npz" if windows else "sub/x.npz")
    assert relative_to_root(linked_root / "y.npz", linked_root / "link" / "..") == ("y.npz" if windows else None)


def test_outside_root(linked_root, tmp_path):
    assert relative_to_root(tmp_path / "elsewhere" / "y.npz", linked_root) is None


@pytest.mark.parametrize("text", ["/home/x/clip.npz", "\\\\nas\\share\\clip.npz", "\\data\\clip.npz",
                                  "C:\\data\\clip.npz", "c:/data/clip.npz"])
def test_check_relative_refuses_posix_and_windows_absolute_paths_on_every_os(text):
    with pytest.raises(ValueError, match="absolute"):
        check_relative({"human_meta": {"sources": ["set/a.npz", text]}}, "meta")


def test_check_relative_keeps_relative_paths_and_root_prefixes():
    check_relative({"source": "set/clip.npz", "windows": "set\\clip.npz", "model": "assets:robots/g1.urdf",
                    "drive": "C:", "empty": "", "n": 3}, "meta")
