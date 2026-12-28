from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hadamard_index import (
    DEFAULT_ROTATION_SEED,
    HadamardStore,
    IVFRaBitQIndex,
    encode_rabitq_1bit,
    encode_rabitq_4bit_split,
    encode_rabitq_subspace,
    fastscan_pack_blocks,
    fit_nuisance_subspace,
    fit_spherical_kmeans,
    hamming_search_topk,
    load_native_lib,
    orthogonal_project,
    pack_bits_256,
    rabitq_search_packed_topk,
    rabitq_search_topk,
)
from hadamard_index._native import scoped_native_seed


def _unit_random(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    x = rng.standard_normal((n, dim)).astype(np.float32)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL test requires POSIX")
def test_store_sigkill_mid_add_recovers_and_stays_aligned(tmp_path: Path) -> None:
    idx_dir = tmp_path / "sigkill_store"
    rng = np.random.default_rng(2026)
    vecs = _unit_random(rng, 24, 256)
    np.save(tmp_path / "vecs.npy", vecs)

    store = HadamardStore(idx_dir, dim=256, bits_per_dim=1, store_int8=True)
    try:
        assert store.add([f"d:{i}" for i in range(8)], vecs[:8]) == 8
    finally:
        store.close()

    crash_script = f"""
import os, signal, numpy as np
from hadamard_index import HadamardStore
import hadamard_index.store as st_mod

vecs = np.load({str(tmp_path / "vecs.npy")!r})
orig_append = st_mod._append_bytes_nofollow
calls = [0]
def kill_after_bits(path, data):
    orig_append(path, data)
    calls[0] += 1
    if calls[0] == 1:
        os.kill(os.getpid(), signal.SIGKILL)

st_mod._append_bytes_nofollow = kill_after_bits
s = HadamardStore({str(idx_dir)!r})
s.add([f"d:{{i}}" for i in range(8, 16)], vecs[8:16])
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run([sys.executable, "-c", crash_script], env=env, check=False)
    assert proc.returncode == -signal.SIGKILL

    assert (idx_dir / "bits_256.bin").stat().st_size == 16 * 32
    assert (idx_dir / "factors.bin").stat().st_size == 8 * 4

    reopened = HadamardStore(idx_dir)
    try:
        assert reopened.n == 8
        assert (idx_dir / "bits_256.bin").stat().st_size == 8 * 32
        assert (idx_dir / "factors.bin").stat().st_size == 8 * 4
        assert reopened.add([f"d:{i}" for i in range(8, 24)], vecs[8:24]) == 16
        assert reopened.n == 24
        for target in (0, 7, 8, 15, 23):
            hits = reopened.search(vecs[target], top_k=3)
            assert hits[0]["doc_id"] == f"d:{target}"
            assert hits[0]["vec_cos"] > 0.99
    finally:
        reopened.close()


def test_store_use_after_close_raises_runtime_error(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    vecs = _unit_random(rng, 10, 256)
    store = HadamardStore(tmp_path / "closed_store", dim=256)
    store.add([f"d:{i}" for i in range(10)], vecs, titles=[f"Doc {i}" for i in range(10)])
    store.close()
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.search(vecs[0], top_k=2, query_text="Doc")
    with pytest.raises(RuntimeError, match="closed"):
        store.add(["x"], vecs[:1])
    with pytest.raises(RuntimeError, match="closed"):
        store.delete(["d:0"])
    with pytest.raises(RuntimeError, match="closed"):
        store.stats()
    with pytest.raises(RuntimeError, match="closed"):
        store.reload_tail()


def test_store_rejects_mismatched_reopen_args_and_centroid(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    vecs = _unit_random(rng, 16, 256)
    c1 = vecs.mean(axis=0).astype(np.float32)
    c2 = (-c1).astype(np.float32)

    s = HadamardStore(tmp_path / "cfg_store", dim=256, bits_per_dim=1, seed=12345, centroid=c1)
    try:
        s.add([f"d:{i}" for i in range(16)], vecs)
    finally:
        s.close()

    with pytest.raises(ValueError, match="dim"):
        HadamardStore(tmp_path / "cfg_store", dim=128)
    with pytest.raises(ValueError, match="bits_per_dim"):
        HadamardStore(tmp_path / "cfg_store", bits_per_dim=2)
    with pytest.raises(ValueError, match="seed"):
        HadamardStore(tmp_path / "cfg_store", seed=99999)
    with pytest.raises(ValueError, match="centroid"):
        HadamardStore(tmp_path / "cfg_store", centroid=c2)
    with pytest.raises(ValueError, match="centroid"):
        HadamardStore(tmp_path / "cfg_store", centroid=None)

    s_ok = HadamardStore(tmp_path / "cfg_store", dim=256, bits_per_dim=1, seed=12345, centroid=c1)
    try:
        assert s_ok.n == 16
    finally:
        s_ok.close()

    (tmp_path / "cfg_store" / "centroid.bin").write_bytes(b"\x00" * 100)
    with pytest.raises(ValueError, match="centroid"):
        HadamardStore(tmp_path / "cfg_store")


def test_store_corrupted_sidecars_and_post_commit_meta_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    vecs = _unit_random(rng, 12, 256)
    idx_dir = tmp_path / "sidecar_store"

    s = HadamardStore(idx_dir, dim=256, store_int8=False)
    try:
        assert s.add([f"d:{i}" for i in range(6)], vecs[:6], codes=[1, 2, 3, 4, 5, 6]) == 6
    finally:
        s.close()

    with open(idx_dir / "codes.bin", "r+b") as fh:
        fh.truncate(3)

    s2 = HadamardStore(idx_dir)
    try:
        assert s2.n == 3
        assert list(s2.codes) == [1, 2, 3]
        assert s2.add(["d:new"], vecs[6:7], codes=[9]) == 1
        assert list(s2.codes) == [1, 2, 3, 9]

        def fail_meta(_n: int) -> None:
            raise OSError("simulated disk full on meta")

        monkeypatch.setattr(s2, "_write_meta", fail_meta)
        assert s2.add(["d:after"], vecs[7:8], codes=[7]) == 1
        assert s2.n == 5
    finally:
        s2.close()

    s3 = HadamardStore(idx_dir)
    try:
        assert s3.n == 5
        assert s3.add(["d:more"], vecs[8:9], codes=[8]) == 1
        assert s3.n == 6
    finally:
        s3.close()

    fac = np.fromfile(idx_dir / "factors.bin", dtype=np.float32)
    fac[1] = np.nan
    fac.tofile(idx_dir / "factors.bin")
    with pytest.raises(ValueError, match="non-finite"):
        HadamardStore(idx_dir)


def test_store_delete_upsert_4bit_split_unicode_fts_and_strict_inputs(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    vecs = _unit_random(rng, 64, 256)
    c = vecs.mean(axis=0).astype(np.float32)
    idx_dir = tmp_path / "split4_store"

    store = HadamardStore(idx_dir, dim=256, bits_per_dim=4, store_int8=False, centroid=c)
    try:
        titles: list[str | None] = [
            "Café Zürich menu" if i == 0 else ("日本語のテスト" if i == 1 else (None if i == 2 else f"Entry {i}"))
            for i in range(40)
        ]
        assert store.add([f"d:{i}" for i in range(40)], vecs[:40], titles=titles) == 40
        st = store.stats()
        assert st["n_vectors"] == 40
        assert st["bits_per_dim"] == 4

        hits4 = store.search(vecs[15], top_k=5)
        assert hits4[0]["doc_id"] == "d:15"
        assert hits4[0]["vec_cos"] > 0.96

        cafe_hits = store.search(vecs[0], top_k=5, query_text="Café Zürich", fusion="rrf")
        assert cafe_hits[0]["doc_id"] == "d:0"
        jp_hits = store.search(vecs[1], top_k=5, query_text="日本語", fusion="rrf")
        assert jp_hits[0]["doc_id"] == "d:1"

        none_hits = store.search(vecs[10], top_k=5, query_text="none", fusion="rrf")
        assert all(h["title"] != "None" for h in none_hits)

        with pytest.raises(ValueError, match="duplicate"):
            store.add(["d:15"], vecs[50:51], on_duplicate="error")

        assert store.add(["d:15"], vecs[50:51], titles=["Updated 15"], on_duplicate="update") == 1
        st_upd = store.stats()
        assert st_upd["n_live"] == 40
        assert st_upd["n_deleted"] == 1
        upd_hits = store.search(vecs[50], top_k=3)
        assert upd_hits[0]["doc_id"] == "d:15"
        assert upd_hits[0]["title"] == "Updated 15"

        assert store.delete(["d:15", "d:16", "missing:id"]) == 2
        st_del = store.stats()
        assert st_del["n_live"] == 38
        assert st_del["n_deleted"] == 3
        post_del = store.search(vecs[50], top_k=5)
        assert all(h["doc_id"] != "d:15" for h in post_del)

        with pytest.raises(ValueError, match="!= dim"):
            store.search(np.concatenate([vecs[0], vecs[1]]), top_k=3)
        with pytest.raises(ValueError, match="single vector"):
            store.search(vecs[:2], top_k=3)
        with pytest.raises(ValueError, match="non-negative"):
            store.search(vecs[0], top_k=3, min_year=-10)
    finally:
        store.close()

    reopened = HadamardStore(idx_dir)
    try:
        assert reopened.stats()["n_live"] == 38
        assert reopened.stats()["n_deleted"] == 3
        hits = reopened.search(vecs[50], top_k=5)
        assert all(h["doc_id"] != "d:15" for h in hits)
    finally:
        reopened.close()


def test_ivf_save_load_mmap_fallback_and_quantize_edge_cases(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    vecs = _unit_random(rng, 256, 256)

    for bits, store_i8 in ((1, True), (2, False), (4, False)):
        ivf = IVFRaBitQIndex.build(vecs, n_lists=8, bits_per_dim=bits, store_int8=store_i8, seed=11)
        save_dir = tmp_path / f"ivf_{bits}b"
        ivf.save(save_dir)
        q = vecs[42] * np.float32(5.0)
        idx_orig, sc_orig = ivf.search(q, out_k=10, nprobe=20, cand_k=4)
        assert len(idx_orig) == 10
        assert int(idx_orig[0]) == 42

        loaded = IVFRaBitQIndex.load(save_dir, mmap=True)
        try:
            idx_ld, sc_ld = loaded.search(q, out_k=10, nprobe=20, cand_k=64)
            assert int(idx_ld[0]) == 42
            assert abs(float(sc_ld[0]) - float(sc_orig[0])) < 1e-4

            idx_py, sc_py = loaded.search(q, out_k=10, nprobe=8, cand_k=64, use_native=False)
            assert int(idx_py[0]) == 42
            assert abs(float(sc_py[0]) - float(sc_ld[0])) < 5e-2
        finally:
            loaded.close()

        with pytest.raises(RuntimeError, match="closed"):
            loaded.search(q, out_k=5)

    sym_dir = tmp_path / "sym_ivf"
    sym_dir.symlink_to(tmp_path / "ivf_1b")
    with pytest.raises(ValueError, match="symlink"):
        IVFRaBitQIndex.load(sym_dir)

    b1d = pack_bits_256(vecs[0], hadamard=True)
    b2d = pack_bits_256(vecs[:2], hadamard=True)
    assert b1d.shape == (16,) and b1d.dtype == np.uint16
    assert np.array_equal(b1d, b2d[0])

    enc = encode_rabitq_1bit(vecs[:64], hadamard=2)
    fc = np.asarray([0, 6, 3, 9] * 16, dtype=np.uint8)
    i_c, d_c = hamming_search_topk(enc.codes, vecs[0], 10, filter_codes=fc, filter_mode=-2, hadamard=2, use_native=True)
    i_p, d_p = hamming_search_topk(
        enc.codes, vecs[0], 10, filter_codes=fc, filter_mode=-2, hadamard=2, use_native=False
    )
    assert int(i_c[0]) == 0 and int(i_p[0]) == 0
    assert np.array_equal(d_c, d_p)
    assert all(int(fc[i]) in (0, 6) for i in i_p)

    packed = fastscan_pack_blocks(enc.codes)
    oversized = np.concatenate([packed.reshape(-1), np.zeros(128, dtype=np.uint8)])
    i_ov, _ = rabitq_search_packed_topk(
        oversized, 64, vecs[0], 16, 5, dim=256, bits_per_dim=1, factors=enc.factors, use_native=False
    )
    assert int(i_ov[0]) == 0

    with pytest.raises(ValueError, match="proj_mu"):
        rabitq_search_topk(enc.codes, vecs[0], 16, 5, dim=256, centroid=vecs[0])

    bad_u = np.ones((2, 256), dtype=np.float32)
    with pytest.raises(ValueError, match="orthonormal"):
        encode_rabitq_subspace(vecs[:16], bad_u, bits_per_dim=1)
    with pytest.raises(ValueError, match="orthonormal"):
        encode_rabitq_4bit_split(vecs[:16], basis_u=bad_u)

    with pytest.raises(ValueError, match="rank"):
        fit_nuisance_subspace(vecs[:16], rank=33)
    with pytest.raises(ValueError):
        fit_spherical_kmeans(np.empty((0, 256), dtype=np.float32))

    u1 = np.zeros((1, 256), dtype=np.float32)
    u1[0, 0] = 1.0
    zero_res = orthogonal_project(u1[0], u1, alpha=1.0)
    assert float(np.linalg.norm(zero_res)) == 0.0

    lib = load_native_lib()
    assert lib is not None
    with scoped_native_seed(lib, 0x123456789ABCDEF0):
        assert int(lib.hadamard_get_thread_seed()) == 0x123456789ABCDEF0
        with scoped_native_seed(lib, None):
            assert int(lib.hadamard_get_thread_seed()) == DEFAULT_ROTATION_SEED
        assert int(lib.hadamard_get_thread_seed()) == 0x123456789ABCDEF0
    assert int(lib.hadamard_get_thread_seed()) == DEFAULT_ROTATION_SEED
