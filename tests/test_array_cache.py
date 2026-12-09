"""array_cache: the disk cache of derived tables (keys by content, tables read back bit for bit)."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting import array_cache, paths
from extreme_motion_retargeting.array_cache import array_key, cached_arrays


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CACHE_DIR", tmp_path)
    monkeypatch.delenv(array_cache.ARRAY_CACHE_ENV, raising=False)
    return tmp_path / array_cache.ARRAY_CACHE_SUBDIR


def test_key_follows_the_content_not_the_location(tmp_path):
    a = np.arange(6, dtype=np.float64).reshape(2, 3)
    f1, f2 = tmp_path / "one.txt", tmp_path / "sub" / "two.txt"
    f2.parent.mkdir()
    f1.write_text("same", encoding="utf-8")
    f2.write_text("same", encoding="utf-8")
    assert array_key(a, f1, "x", 3) == array_key(a.copy(), f2, "x", 3)
    f2.write_text("other", encoding="utf-8")
    assert array_key(a, f1) != array_key(a, f2)
    # shape, dtype, value, order and kind of the parts all count
    keys = {
        array_key(a),
        array_key(a.reshape(3, 2)),
        array_key(a.astype(np.float32)),
        array_key(a + 1e-16 * (a > 0) + 0.0),
        array_key(a, None),
        array_key([a]),
        array_key("1"),
        array_key(1),
        array_key(1.0),
        array_key(b"1"),
    }
    assert len(keys) == 9  # a + 1e-16 rounds back to a: the same key as array_key(a)
    assert array_key({"b": 1, "a": 2}) == array_key({"a": 2, "b": 1})
    with pytest.raises(TypeError):
        array_key(object())


def test_key_follows_the_builder_code():
    def one(x):
        return x + 1

    def two(x):
        return x + 2

    assert array_key(one) == array_key(one) != array_key(two)


def test_table_is_built_once_and_read_back_bit_for_bit(cache_dir):
    rng = np.random.default_rng(0)
    tables = {"x": rng.normal(size=(5, 4, 4)), "i": rng.integers(0, 9, size=7), "m": rng.random(6) > 0.5,
              "tiny": np.array([np.nextafter(1.0, 2.0), 5e-324, -0.0, np.inf])}
    calls = []

    def build():
        calls.append(1)
        return tables

    first = cached_arrays("demo", "k1", build)
    again = cached_arrays("demo", "k1", build)
    assert len(calls) == 1 and (cache_dir / "demo_k1.npz").is_file()
    for k, v in tables.items():
        for out in (first, again):
            assert out[k].dtype == v.dtype and out[k].shape == v.shape and out[k].tobytes() == v.tobytes()
    cached_arrays("demo", "k2", build)  # another key: another table
    assert len(calls) == 2
    assert not list(cache_dir.glob("*.tmp*"))


def test_broken_file_and_switch(cache_dir, monkeypatch):
    calls = []

    def build():
        calls.append(1)
        return {"x": np.arange(3.0)}

    cache_dir.mkdir(parents=True)
    (cache_dir / "demo_k.npz").write_bytes(b"not a zip file")
    assert np.array_equal(cached_arrays("demo", "k", build)["x"], np.arange(3.0))  # rebuilt and stored again
    assert np.array_equal(cached_arrays("demo", "k", build)["x"], np.arange(3.0)) and len(calls) == 1
    monkeypatch.setenv(array_cache.ARRAY_CACHE_ENV, "0")
    assert array_cache.array_cache_dir() is None
    cached_arrays("demo", "k", build)
    cached_arrays("demo", "other", build)
    assert len(calls) == 3 and not (cache_dir / "demo_other.npz").exists()


def test_pad_shape_operators_from_the_cache(cache_dir):
    pytest.importorskip("frax")
    from extreme_motion_retargeting.tasks.dexterous.model import cached_pad_shape_operators, pad_shape_operators

    rng = np.random.default_rng(1)
    pts = rng.normal(size=(3, 40, 3)) * 0.01
    nrm = rng.normal(size=(3, 40, 3))
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    valid = rng.random((3, 40)) > 0.2
    ref = pad_shape_operators(pts, nrm, valid)
    for _ in range(2):  # built, then read
        assert cached_pad_shape_operators(pts, nrm, valid).tobytes() == ref.tobytes()
    assert len(list(cache_dir.glob("pad_shape_*.npz"))) == 1
    cached_pad_shape_operators(pts, nrm, valid, k=6)
    assert len(list(cache_dir.glob("pad_shape_*.npz"))) == 2
