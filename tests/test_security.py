"""Adversarial security & memory-safety regression tests for hadamard-index."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

from hadamard_index import (
    HadamardStore,
    IVFRaBitQIndex,
    encode_rabitq_1bit,
    fastscan_pack_blocks,
    hamming_search_topk,
    load_native_lib,
    rabitq_search_packed_topk,
    rabitq_search_topk,
)
from hadamard_index._native import _LIB_CACHE


def _unit_random(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    x = rng.standard_normal((n, dim)).astype(np.float32)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_store_never_loads_planted_dylib_from_index_dir(tmp_path: Path) -> None:
    """Opening an untrusted HadamardStore directory must NEVER execute a planted shared library."""
    idx_dir = tmp_path / "untrusted_index"
    idx_dir.mkdir(mode=0o700)
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform.startswith("win") else ".so")
    # Plant fake shared libraries with matching prefix inside the untrusted data directory.
    planted = idx_dir / f"libhadamard_fastscan-0000000000000000{ext}"
    planted.write_bytes(b"NOT_A_VALID_BINARY_PAYLOAD")

    rng = np.random.default_rng(1)
    vecs = _unit_random(rng, 20, 256)
    store = HadamardStore(idx_dir, dim=256)
    try:
        assert store.add([f"d:{i}" for i in range(20)], vecs) == 20
        hits = store.search(vecs[5], top_k=3)
        assert hits[0]["doc_id"] == "d:5"
        # Ensure no compiled library was placed into or cached under the untrusted data directory.
        assert idx_dir.resolve() not in _LIB_CACHE
        assert list(idx_dir.glob(f"libhadamard_fastscan-*{ext}")) == [planted]
    finally:
        store.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions check")
def test_native_loader_rejects_symlink_and_world_writable_cache(tmp_path: Path) -> None:
    # 1. Symlink cache dir must be refused.
    real_dir = tmp_path / "real_cache"
    real_dir.mkdir(mode=0o700)
    sym_dir = tmp_path / "sym_cache"
    sym_dir.symlink_to(real_dir)
    assert load_native_lib(sym_dir) is None

    # 2. Group/world-writable cache dir must be refused.
    writable_dir = tmp_path / "world_writable_cache"
    writable_dir.mkdir()
    os.chmod(writable_dir, 0o777)
    try:
        assert (os.lstat(writable_dir).st_mode & 0o022) != 0
        assert load_native_lib(writable_dir) is None
    finally:
        os.chmod(writable_dir, 0o700)

    # 3. Private 0700 cache dir compiles, pins SHA-256 sidecar, and detects tampered binary.
    priv_dir = tmp_path / "priv_cache"
    lib = load_native_lib(priv_dir)
    assert lib is not None
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    libs = list(priv_dir.glob(f"libhadamard_fastscan-*{ext}"))
    hashes = list(priv_dir.glob("libhadamard_fastscan-*.sha256"))
    assert len(libs) == 1
    assert len(hashes) == 1
    assert (os.lstat(priv_dir).st_mode & 0o077) == 0
    assert (stat.S_IMODE(os.lstat(hashes[0]).st_mode) & 0o077) == 0

    # Simulate a tampered cached binary in a fresh private directory (without O_TRUNC on a live dlopen inode)
    # -> loader must detect the SHA-256 mismatch and safely recompile a fresh binary.
    tampered_dir = tmp_path / "tampered_cache"
    tampered_dir.mkdir(mode=0o700)
    tampered_lib = tampered_dir / libs[0].name
    tampered_hash = tampered_dir / hashes[0].name
    tampered_lib.write_bytes(b"TAMPERED_BINARY")
    tampered_hash.write_text(hashes[0].read_text(encoding="utf-8"), encoding="utf-8")
    os.chmod(tampered_lib, 0o700)
    os.chmod(tampered_hash, 0o600)
    reloaded = load_native_lib(tampered_dir)
    assert reloaded is not None
    assert tampered_lib.read_bytes() != b"TAMPERED_BINARY"


@pytest.mark.parametrize(
    "bad_meta",
    [
        json.dumps({"dim": 999999, "bits_per_dim": 1}),
        json.dumps({"dim": 0, "bits_per_dim": 1}),
        json.dumps({"dim": 256, "bits_per_dim": 99}),
        json.dumps({"dim": 256, "bits_per_dim": 1, "bits_rotation": "../../etc/passwd"}),
        json.dumps(["not", "an", "object"]),
    ],
)
def test_store_rejects_tampered_meta_json(tmp_path: Path, bad_meta: str) -> None:
    idx_dir = tmp_path / "bad_meta"
    idx_dir.mkdir()
    (idx_dir / "meta.json").write_text(bad_meta, encoding="utf-8")
    with pytest.raises(ValueError):
        HadamardStore(idx_dir)


def test_store_rejects_symlinks_inside_index_dir(tmp_path: Path) -> None:
    target = tmp_path / "victim.txt"
    target.write_text("do not overwrite", encoding="utf-8")

    idx_dir = tmp_path / "sym_idx"
    idx_dir.mkdir()
    (idx_dir / "meta.json").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        HadamardStore(idx_dir)

    # SQLite WAL sidecar symlink must also be refused.
    wal_dir = tmp_path / "sym_wal"
    wal_dir.mkdir()
    (wal_dir / "docs.sqlite-wal").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        HadamardStore(wal_dir)


def test_store_sqlite_hardening_large_batch_dupes_and_fts_injection(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    # > 1,000 docs in a single add() call (exceeds legacy SQLITE_MAX_VARIABLE_NUMBER=999).
    n = 1_250
    vecs = _unit_random(rng, n, 256)
    ids = [f"doc:{i}" for i in range(n)]
    # Inject duplicate doc_ids inside the same batch.
    ids[10] = ids[0]
    titles = [f"Entry {i}" for i in range(n)]

    store = HadamardStore(tmp_path / "hardened_store", dim=256)
    try:
        # Verify PRAGMA trusted_schema = OFF and PRAGMA cell_size_check = ON.
        ts = store.conn.execute("PRAGMA trusted_schema").fetchone()
        assert ts is not None and int(ts[0]) == 0
        cs = store.conn.execute("PRAGMA cell_size_check").fetchone()
        assert cs is not None and int(cs[0]) == 1

        # Reject object-dtype arrays cleanly.
        with pytest.raises(TypeError, match="object"):
            store.add(["obj:0"], np.array([None] * 256, dtype=object))

        added = store.add(ids, vecs, titles=titles)
        assert added == n - 1  # In-batch duplicate deduplicated cleanly.

        # Adversarial FTS5 / SQL injection and oversized 100 KB DoS payloads must never crash or alter DB state.
        for payload in (
            "' OR 1=1 --",
            '"; DROP TABLE docs; --',
            "title:* NEAR(entry 1)",
            '"""',
            "hello\x00world",
            "entry " * 20_000,
            "   ",
        ):
            hits = store.search(vecs[0], top_k=5, query_text=payload, fusion="rrf")
            assert len(hits) == 5

        # Verify docs table is intact.
        cnt = store.conn.execute("SELECT COUNT(*) FROM docs").fetchone()
        assert cnt is not None and int(cnt[0]) == n - 1

        # Corrupt a row's meta_json directly in SQLite -> search must recover gracefully.
        store.conn.execute("UPDATE docs SET meta_json = '{not valid json' WHERE idx = 0")
        store.conn.commit()
        hits = store.search(vecs[0], top_k=3)
        assert hits[0]["doc_id"] == "doc:0"
        assert hits[0]["metadata"] == {}
    finally:
        store.close()


def test_store_rejects_nan_inf_and_invalid_ranges(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    vecs = _unit_random(rng, 4, 256)
    store = HadamardStore(tmp_path / "val_store", dim=256)
    try:
        bad_vecs = vecs.copy()
        bad_vecs[2, 5] = np.nan
        with pytest.raises(ValueError, match="finite"):
            store.add(["a", "b", "c", "d"], bad_vecs)

        with pytest.raises(ValueError, match="uint8"):
            store.add(["a", "b", "c", "d"], vecs, codes=[0, 1, 256, 3])

        with pytest.raises(ValueError, match="int16"):
            store.add(["a", "b", "c", "d"], vecs, years=[2020, 2021, 70000, 2022])

        with pytest.raises(ValueError, match="titles length"):
            store.add(["a", "b", "c", "d"], vecs, titles=["only one"])

        assert store.add(["a", "b", "c", "d"], vecs) == 4
        q_nan = vecs[0].copy()
        q_nan[0] = np.inf
        with pytest.raises(ValueError, match="finite"):
            store.search(q_nan, top_k=2)
    finally:
        store.close()


def test_ffi_bounds_and_poisoned_metadata_safety(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n, dim = 64, 256
    vecs = _unit_random(rng, n, dim)
    enc = encode_rabitq_1bit(vecs, hadamard=2, cache_dir=tmp_path)
    packed = fastscan_pack_blocks(enc.codes, cache_dir=tmp_path)
    q = vecs[10]

    # Undersized FFI arrays must raise ValueError instead of C heap over-read.
    with pytest.raises(ValueError, match="factors"):
        rabitq_search_topk(enc.codes, q, 16, 5, dim=dim, bits_per_dim=1, factors=enc.factors[:5], cache_dir=tmp_path)
    with pytest.raises(ValueError, match="int8_vecs"):
        rabitq_search_topk(
            enc.codes,
            q,
            16,
            5,
            dim=dim,
            bits_per_dim=1,
            int8_vecs=np.zeros((5, dim), dtype=np.int8),
            cache_dir=tmp_path,
        )
    with pytest.raises(ValueError, match="packed_codes"):
        rabitq_search_packed_topk(packed[:1], n, q, 16, 5, dim=dim, bits_per_dim=1, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="q_vec"):
        rabitq_search_topk(enc.codes, q[:10], 16, 5, dim=dim, bits_per_dim=1, cache_dir=tmp_path)

    # Poisoned NaN/Inf factors must never crash or emit NaN scores.
    poisoned_factors = enc.factors.copy()
    poisoned_factors[0] = np.nan
    poisoned_factors[1] = np.inf
    poisoned_factors[2] = -np.inf
    poisoned_factors[3] = np.float32(1e38)
    idx, sc = rabitq_search_topk(
        enc.codes, q, 32, 10, dim=dim, bits_per_dim=1, factors=poisoned_factors, cache_dir=tmp_path
    )
    assert len(idx) > 0
    assert bool(np.all(np.isfinite(sc)))

    idx_p, sc_p = rabitq_search_packed_topk(
        packed, n, q, 32, 10, dim=dim, bits_per_dim=1, factors=poisoned_factors, cache_dir=tmp_path
    )
    assert len(idx_p) > 0
    assert bool(np.all(np.isfinite(sc_p)))

    # Out-of-range filter modes must return empty results without uint8 truncation wraparound.
    fc = np.zeros(n, dtype=np.uint8)
    i_h, _ = hamming_search_topk(enc.codes, q, 5, filter_codes=fc, filter_mode=256, cache_dir=tmp_path)
    assert len(i_h) == 0
    i_r, _ = rabitq_search_topk(enc.codes, q, 16, 5, dim=dim, filter_codes=fc, filter_mode=256, cache_dir=tmp_path)
    assert len(i_r) == 0
    i_r2, _ = rabitq_search_topk(enc.codes, q, 16, 5, dim=dim, filter_codes=fc, filter_mode=-99, cache_dir=tmp_path)
    assert len(i_r2) == 0

    # IVFRaBitQIndex must reject non-finite inputs and handle non-finite queries safely.
    bad_corpus = vecs.copy()
    bad_corpus[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        IVFRaBitQIndex.build(bad_corpus, n_lists=4, cache_dir=tmp_path)

    ivf = IVFRaBitQIndex.build(vecs, n_lists=4, bits_per_dim=1, store_int8=False, cache_dir=tmp_path)
    q_nan = q.copy()
    q_nan[0] = np.nan
    i_ivf, s_ivf = ivf.search(q_nan, out_k=5, nprobe=2, cache_dir=tmp_path)
    assert len(i_ivf) == 0 and len(s_ivf) == 0
