"""Fast clip preparation helpers (src/emr/prep.py)."""

import threading
import time

from emr.prep import BoundedLRU, Memo, build_lock, clear_all_lrus, reserve


def test_bounded_lru_evicts_oldest_and_clears_globally():
    cache: BoundedLRU[str, int] = BoundedLRU(2)
    assert cache.put("a", 1) == 1
    cache["b"] = 2
    assert cache.touch("a") == 1
    cache["c"] = 3
    assert list(cache.keys()) == ["a", "c"]
    assert cache.get_touch("missing", -1) == -1
    assert cache.get_touch("a") == 1 and list(cache.keys()) == ["c", "a"]
    assert clear_all_lrus() >= 2
    assert len(cache) == 0


def test_program_budget_reclaim_if_needed(monkeypatch):
    from emr.solvers import jax_setup

    budget = jax_setup.ProgramBudget()
    cache = jax_setup.CompiledCache(4)
    # Attach to isolated budget for deterministic testing without touching global PROGRAMS.
    budget.register(cache)
    cache["old"] = "p0"
    cache["new"] = "p1"
    counts = iter([62_000, 30_000])
    monkeypatch.setattr(jax_setup, "map_count", lambda: next(counts, 30_000))
    monkeypatch.setattr(jax_setup, "map_limit", lambda: 65_530)
    dropped = budget.reclaim_if_needed(reserve=25_000)
    assert dropped == 1 and "old" not in cache and "new" in cache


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
