from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from hadamard_index import (
    HADAMARD_ROTATION_V2_TAG,
    SUPPORTED_DIMS,
    HadamardStore,
    encode_rabitq_1bit,
    encode_rabitq_2bit,
    fit_nuisance_subspace,
    fused_search_topk,
    hadamard_rotate,
    hamming_search_topk,
    load_native_lib,
    native_scan_available,
    orthogonal_project,
    pack_bits_256,
    quantize_int8,
    quantize_int8_256,
    rabitq_search_topk,
)


def _unit_random(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    x = rng.standard_normal((n, dim)).astype(np.float32)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_store_add_search_reload_and_hybrid_fts(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    vecs = _unit_random(rng, 200, 256)
    ids = [f"img:{i}" for i in range(200)]
    titles = [f"Photo {i}" if i != 77 else "Golden retriever sunset beach" for i in range(200)]

    store = HadamardStore(tmp_path / "idx")
    try:
        added = store.add(ids, vecs, titles=titles, years=[2020 + (i % 6) for i in range(200)])
        assert added == 200
        assert store.add(ids[:5], vecs[:5]) == 0
        st = store.stats()
        assert st["n_vectors"] == 200
        assert st["hadamard"] is True
        assert st["bits_rotation"] == HADAMARD_ROTATION_V2_TAG
        assert st["rabitq"] is True
        assert native_scan_available(tmp_path / "idx") is True

        hits = store.search(vecs[77], top_k=5, query_text="golden retriever beach")
        assert hits[0]["doc_id"] == "img:77"
        assert hits[0]["vec_cos"] > 0.99

        rrf_hits = store.search(vecs[77], top_k=5, query_text="golden retriever beach", fusion="rrf")
        assert rrf_hits[0]["doc_id"] == "img:77"
        assert rrf_hits[0]["vec_cos"] > 0.99

        yr_hits = store.search(vecs[77], top_k=5, min_year=2025, max_year=2025, query_text="golden retriever")
        assert all(h["year"] == 2025 for h in yr_hits)
    finally:
        store.close()


def test_orthogonal_project_removes_nuisance_direction() -> None:
    u = np.zeros((1, 256), dtype=np.float32)
    u[0, 0] = 1.0
    q = np.zeros(256, dtype=np.float32)
    q[0], q[1] = 0.8, 0.6
    out = orthogonal_project(q, u, alpha=0.7)
    assert float(out[0]) < float(q[0])
    assert float(out[1]) > float(q[1])
    assert abs(float(np.linalg.norm(out)) - 1.0) < 1e-5


def test_fit_nuisance_subspace_and_orthonormalize() -> None:
    rng = np.random.default_rng(11)
    nuisance = np.zeros((64, 512), dtype=np.float32)
    nuisance[:, :4] = rng.standard_normal((64, 4)).astype(np.float32) * 5.0
    nuisance += rng.standard_normal((64, 512)).astype(np.float32) * 0.05
    basis = fit_nuisance_subspace(nuisance, rank=4)
    assert basis.shape == (4, 512)
    gram = basis @ basis.T
    assert float(np.max(np.abs(gram - np.eye(4, dtype=np.float32)))) < 1e-4

    q = np.zeros(512, dtype=np.float32)
    q[0], q[10] = 0.9, 0.4358899
    q /= float(np.linalg.norm(q))
    proj = orthogonal_project(q, basis, alpha=1.0)
    assert abs(float(proj[0])) < 0.05
    assert float(proj[10]) > 0.95

    raw_basis = np.zeros((2, 128), dtype=np.float32)
    raw_basis[0, 0] = 3.0
    raw_basis[1, 0] = 2.0
    raw_basis[1, 1] = 4.0
    q128 = np.zeros(128, dtype=np.float32)
    q128[0], q128[1], q128[2] = 0.5, 0.5, 0.70710677
    p128 = orthogonal_project(q128, raw_basis, alpha=1.0, orthonormalize=True)
    assert abs(float(p128[0])) < 1e-5
    assert abs(float(p128[1])) < 1e-5
    assert abs(float(p128[2]) - 1.0) < 1e-5


@pytest.mark.parametrize("dim", SUPPORTED_DIMS)
@pytest.mark.parametrize("rounds", [1, 2])
def test_hadamard_rotate_orthogonality_and_c_parity(dim: int, rounds: int, tmp_path: Path) -> None:
    rng = np.random.default_rng(100 + dim + rounds)
    vecs = _unit_random(rng, 32, dim)
    rot_py = hadamard_rotate(vecs, rounds=rounds)
    gram_orig = vecs @ vecs.T
    gram_rot = rot_py @ rot_py.T
    assert float(np.max(np.abs(gram_orig - gram_rot))) < 1e-4

    lib = load_native_lib(tmp_path)
    assert lib is not None
    out_c = np.empty(dim, dtype=np.float32)
    v0 = np.ascontiguousarray(vecs[0], dtype=np.float32)
    rc = int(lib.hadamard_rotate_ex_f32(v0.ctypes.data, out_c.ctypes.data, dim, rounds))
    assert rc == 0
    assert float(np.max(np.abs(out_c - rot_py[0]))) < 1e-5


@pytest.mark.parametrize("dim", [128, 256, 512, 768])
@pytest.mark.parametrize("bits_per_dim", [1, 2])
def test_rabitq_encode_and_search_native_vs_numpy_parity(dim: int, bits_per_dim: int, tmp_path: Path) -> None:
    rng = np.random.default_rng(700 + dim + bits_per_dim)
    mean_dir = rng.standard_normal(dim).astype(np.float32)
    mean_dir = (mean_dir / np.float32(np.linalg.norm(mean_dir))).astype(np.float32)
    vecs = np.float32(0.7) * mean_dir[None, :] + np.float32(0.5) * rng.standard_normal((500, dim)).astype(np.float32)
    vecs = (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)).astype(np.float32)
    centroid = vecs.mean(axis=0).astype(np.float32)

    if bits_per_dim == 1:
        enc_c = encode_rabitq_1bit(vecs, centroid=centroid, hadamard=2, use_native=True, cache_dir=tmp_path)
        enc_py = encode_rabitq_1bit(vecs, centroid=centroid, hadamard=2, use_native=False)
    else:
        enc_c = encode_rabitq_2bit(vecs, centroid=centroid, hadamard=2, use_native=True, cache_dir=tmp_path)
        enc_py = encode_rabitq_2bit(vecs, centroid=centroid, hadamard=2, use_native=False)

    # Allow rare 1-ULP float32 rounding flips right on a quantization threshold.
    assert float(np.mean(enc_c.codes == enc_py.codes)) > 0.999
    assert float(np.max(np.abs(enc_c.factors - enc_py.factors))) < 1e-4
    assert enc_c.proj_mu is not None and enc_py.proj_mu is not None
    assert float(np.max(np.abs(enc_c.proj_mu - enc_py.proj_mu))) < 1e-4

    q = vecs[123]
    idx_c, sc_c = rabitq_search_topk(
        enc_c.codes,
        q,
        64,
        10,
        dim=dim,
        bits_per_dim=bits_per_dim,
        factors=enc_c.factors,
        proj_mu=enc_c.proj_mu,
        int8_vecs=None,
        centroid=centroid,
        hadamard=2,
        use_native=True,
        cache_dir=tmp_path,
    )
    idx_py, sc_py = rabitq_search_topk(
        enc_c.codes,
        q,
        64,
        10,
        dim=dim,
        bits_per_dim=bits_per_dim,
        factors=enc_c.factors,
        proj_mu=enc_c.proj_mu,
        int8_vecs=None,
        centroid=centroid,
        hadamard=2,
        use_native=False,
    )
    assert int(idx_c[0]) == 123
    assert int(idx_py[0]) == 123
    assert abs(float(sc_c[0]) - 1.0) < (0.10 if bits_per_dim == 1 else 0.04)
    assert abs(float(sc_c[0]) - float(sc_py[0])) < 1e-3

    i8, _ = quantize_int8(vecs, use_native=True, cache_dir=tmp_path)
    idx_i8, sc_i8 = rabitq_search_topk(
        enc_c.codes,
        q,
        64,
        10,
        dim=dim,
        bits_per_dim=bits_per_dim,
        factors=enc_c.factors,
        proj_mu=enc_c.proj_mu,
        int8_vecs=i8,
        centroid=centroid,
        hadamard=2,
        use_native=True,
        cache_dir=tmp_path,
    )
    assert int(idx_i8[0]) == 123
    assert float(sc_i8[0]) > 0.99


def test_rabitq_2bit_lower_estimation_error_than_1bit(tmp_path: Path) -> None:
    rng = np.random.default_rng(999)
    n, dim = 2000, 256
    vecs = _unit_random(rng, n, dim)
    q = _unit_random(rng, 1, dim)[0]
    true_cos = vecs @ q

    e1 = encode_rabitq_1bit(vecs, hadamard=2, cache_dir=tmp_path)
    e2 = encode_rabitq_2bit(vecs, hadamard=2, cache_dir=tmp_path)
    idx1, s1 = rabitq_search_topk(e1.codes, q, n, n, dim=dim, bits_per_dim=1, factors=e1.factors, cache_dir=tmp_path)
    idx2, s2 = rabitq_search_topk(e2.codes, q, n, n, dim=dim, bits_per_dim=2, factors=e2.factors, cache_dir=tmp_path)
    rmse1 = float(np.sqrt(np.mean((s1 - true_cos[idx1]) ** 2)))
    rmse2 = float(np.sqrt(np.mean((s2 - true_cos[idx2]) ** 2)))
    assert rmse1 < 0.06
    assert rmse2 < 0.03
    assert rmse2 < rmse1 * 0.6


def test_store_compact_modes_and_matryoshka_768(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    vecs256 = _unit_random(rng, 120, 256)
    centroid256 = vecs256.mean(axis=0).astype(np.float32)
    s2 = HadamardStore(
        tmp_path / "compact_2b",
        dim=256,
        bits_per_dim=2,
        rabitq=True,
        store_int8=False,
        centroid=centroid256,
    )
    try:
        assert s2.add([f"d:{i}" for i in range(120)], vecs256, titles=[f"Doc {i}" for i in range(120)]) == 120
        st = s2.stats()
        assert st["store_int8"] is False
        assert st["bits_per_dim"] == 2
        assert st["bytes_per_vector"] <= 76.0
        hits = s2.search(vecs256[42], top_k=5, query_text="Doc 42", fusion="rrf")
        assert hits[0]["doc_id"] == "d:42"
    finally:
        s2.close()

    s2_reopen = HadamardStore(tmp_path / "compact_2b")
    try:
        assert s2_reopen.dim == 256
        assert s2_reopen.bits_per_dim == 2
        assert s2_reopen.store_int8 is False
        assert s2_reopen.centroid is not None
        assert s2_reopen.proj_mu is not None
        hits = s2_reopen.search(vecs256[42], top_k=3)
        assert hits[0]["doc_id"] == "d:42"
    finally:
        s2_reopen.close()

    vecs768 = _unit_random(rng, 80, 768)
    s768 = HadamardStore(tmp_path / "mrl_768", dim=768, bits_per_dim=1, rabitq=True, store_int8=True)
    try:
        assert s768.add([f"g:{i}" for i in range(80)], vecs768) == 80
        hits = s768.search(vecs768[19], top_k=3)
        assert hits[0]["doc_id"] == "g:19"
        assert hits[0]["vec_cos"] > 0.99
    finally:
        s768.close()


def test_hamming_search_topk(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    vecs = _unit_random(rng, 300, 256)
    bits = pack_bits_256(vecs, hadamard=True)
    idx, dist = hamming_search_topk(bits, vecs[55], 5, hadamard=1, cache_dir=tmp_path)
    assert int(idx[0]) == 55
    assert int(dist[0]) == 0


def test_100k_vector_neon_scan_speed(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 100_000
    vecs = _unit_random(rng, n, 256)
    bits = pack_bits_256(vecs, hadamard=True)
    i8, _ = quantize_int8_256(vecs)
    scratch = np.empty(n, dtype=np.uint16)
    _ = fused_search_topk(bits, i8, vecs[1234], 256, 10, hadamard=True, cache_dir=tmp_path, scratch=scratch)
    t0 = time.perf_counter()
    for _ in range(10):
        idxs, coss = fused_search_topk(
            bits, i8, vecs[1234], 256, 10, hadamard=True, cache_dir=tmp_path, scratch=scratch
        )
    ms = (time.perf_counter() - t0) * 100.0
    assert int(idxs[0]) == 1234
    assert float(coss[0]) > 0.99
    assert ms < 5.0
    print(f"100k NEON Hadamard scan: {ms:.2f} ms/query")
