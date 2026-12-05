"""Fast clip preparation helpers (extreme_motion_retargeting/prep.py)."""

import threading
import time

from extreme_motion_retargeting.prep import Memo, build_lock, reserve


def test_reserve_raises_the_size_of_every_memo():
    m = Memo(limit=2)
    reserve(5)
    assert m.limit >= 5 and Memo(limit=1).limit >= 5
    for k in range(5):
        m.get(k, lambda k=k: k)
    calls = []
    assert m.get(0, lambda: calls.append(1)) == 0 and not calls  # still held


def test_build_lock_builds_once(tmp_path):
    path, builds = tmp_path / "grid.npz", []

    def worker():
        with build_lock(path):
            if path.is_file():
                return
            builds.append(1)
            time.sleep(0.05)
            path.write_text("x", encoding="utf-8")

    th = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert builds == [1]
