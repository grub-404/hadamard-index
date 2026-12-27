from __future__ import annotations

import platform
import time
from pathlib import Path

import numpy as np
import pytest

from hadamard_index import (
    DEFAULT_ROTATION_SEED,
    HADAMARD_ROTATION_V2_TAG,
    SUPPORTED_DIMS,
    HadamardStore,
    IVFRaBitQIndex,
    encode_rabitq_1bit,
    encode_rabitq_2bit,
    encode_rabitq_4bit_split,
    encode_rabitq_subspace,
    fastscan_pack_blocks,
    fit_nuisance_subspace,
    fit_principal_subspace,
    fused_search_topk,
    hadamard_rotate,
    hamming_search_topk,
    load_native_lib,
    native_scan_available,
    orthogonal_project,
    pack_bits_256,
    quantize_int8,
    quantize_int8_256,
    rabitq_search_packed_topk,
    rabitq_search_topk,
)


@pytest.fixture(scope="session")
def native_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("hadamard_native_cache")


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
def test_hadamard_rotate_orthogonality_and_c_parity(dim: int, rounds: int, native_cache: Path) -> None:
    rng = np.random.default_rng(100 + dim + rounds)
    vecs = _unit_random(rng, 32, dim)
    rot_py = hadamard_rotate(vecs, rounds=rounds)
    gram_orig = vecs @ vecs.T
    gram_rot = rot_py @ rot_py.T
    assert float(np.max(np.abs(gram_orig - gram_rot))) < 1e-4

    lib = load_native_lib(native_cache)
    assert lib is not None
    out_c = np.empty(dim, dtype=np.float32)
    v0 = np.ascontiguousarray(vecs[0], dtype=np.float32)
    rc = int(lib.hadamard_rotate_ex_f32(v0.ctypes.data, out_c.ctypes.data, dim, rounds))
    assert rc == 0
    assert float(np.max(np.abs(out_c - rot_py[0]))) < 1e-5


@pytest.mark.parametrize("dim", [128, 256, 512, 768])
@pytest.mark.parametrize("bits_per_dim", [1, 2])
def test_rabitq_encode_and_search_native_vs_numpy_parity(dim: int, bits_per_dim: int, native_cache: Path) -> None:
    rng = np.random.default_rng(700 + dim + bits_per_dim)
    mean_dir = rng.standard_normal(dim).astype(np.float32)
    mean_dir = (mean_dir / np.float32(np.linalg.norm(mean_dir))).astype(np.float32)
    vecs = np.float32(0.7) * mean_dir[None, :] + np.float32(0.5) * rng.standard_normal((500, dim)).astype(np.float32)
    vecs = (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)).astype(np.float32)
    centroid = vecs.mean(axis=0).astype(np.float32)

    if bits_per_dim == 1:
        enc_c = encode_rabitq_1bit(vecs, centroid=centroid, hadamard=2, use_native=True, cache_dir=native_cache)
        enc_py = encode_rabitq_1bit(vecs, centroid=centroid, hadamard=2, use_native=False)
    else:
        enc_c = encode_rabitq_2bit(vecs, centroid=centroid, hadamard=2, use_native=True, cache_dir=native_cache)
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
        cache_dir=native_cache,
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

    i8, _ = quantize_int8(vecs, use_native=True, cache_dir=native_cache)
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
        cache_dir=native_cache,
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
    limit_ms = 5.0 if platform.machine().lower() in ("arm64", "aarch64") else 25.0
    assert ms < limit_ms
    print(f"100k NEON Hadamard scan: {ms:.2f} ms/query")


@pytest.mark.parametrize("n", [1, 16, 37, 250])
@pytest.mark.parametrize("bpv", [16, 32, 64, 192])
def test_fastscan_pack_blocks_native_vs_numpy(n: int, bpv: int, native_cache: Path) -> None:
    rng = np.random.default_rng(1000 + n + bpv)
    codes = rng.integers(0, 256, size=(n, bpv), dtype=np.uint8)
    packed_c = fastscan_pack_blocks(codes, use_native=True, cache_dir=native_cache)
    packed_py = fastscan_pack_blocks(codes, use_native=False)
    assert packed_c.shape == ((n + 15) // 16, bpv, 16)
    assert np.array_equal(packed_c, packed_py)


@pytest.mark.parametrize("dim", [128, 256, 512, 768])
@pytest.mark.parametrize("bits_per_dim", [1, 2])
def test_rabitq_packed_search_parity_and_filtering(dim: int, bits_per_dim: int, native_cache: Path) -> None:
    rng = np.random.default_rng(2000 + dim + bits_per_dim)
    n = 333  # Intentionally non-multiple of 16 to test tail masking.
    vecs = _unit_random(rng, n, dim)
    centroid = vecs.mean(axis=0).astype(np.float32)

    enc = (
        encode_rabitq_1bit(vecs, centroid=centroid, hadamard=2, cache_dir=native_cache)
        if bits_per_dim == 1
        else encode_rabitq_2bit(vecs, centroid=centroid, hadamard=2, cache_dir=native_cache)
    )
    packed = fastscan_pack_blocks(enc.codes, cache_dir=native_cache)
    q = vecs[71]

    idx_row, sc_row = rabitq_search_topk(
        enc.codes,
        q,
        64,
        10,
        dim=dim,
        bits_per_dim=bits_per_dim,
        factors=enc.factors,
        proj_mu=enc.proj_mu,
        centroid=centroid,
        hadamard=2,
        cache_dir=native_cache,
    )
    idx_pk_c, sc_pk_c = rabitq_search_packed_topk(
        packed,
        n,
        q,
        64,
        10,
        dim=dim,
        bits_per_dim=bits_per_dim,
        factors=enc.factors,
        proj_mu=enc.proj_mu,
        centroid=centroid,
        hadamard=2,
        use_native=True,
        cache_dir=native_cache,
    )
    idx_pk_py, sc_pk_py = rabitq_search_packed_topk(
        packed,
        n,
        q,
        64,
        10,
        dim=dim,
        bits_per_dim=bits_per_dim,
        factors=enc.factors,
        proj_mu=enc.proj_mu,
        centroid=centroid,
        hadamard=2,
        use_native=False,
    )

    assert int(idx_pk_c[0]) == 71
    assert int(idx_pk_py[0]) == 71
    assert np.array_equal(idx_pk_c, idx_row)
    assert float(np.max(np.abs(sc_pk_c - sc_row))) < 1e-5
    assert abs(float(sc_pk_c[0]) - float(sc_pk_py[0])) < 1e-3

    # Metadata filtering parity (filter_codes + year range).
    filter_codes = (np.arange(n) % 4).astype(np.uint8)
    years = (2018 + (np.arange(n) % 8)).astype(np.int16)
    idx_f_c, sc_f_c = rabitq_search_packed_topk(
        packed,
        n,
        q,
        64,
        10,
        dim=dim,
        bits_per_dim=bits_per_dim,
        factors=enc.factors,
        proj_mu=enc.proj_mu,
        centroid=centroid,
        filter_codes=filter_codes,
        filter_mode=int(filter_codes[71]),
        years=years,
        min_year=2021,
        max_year=2025,
        hadamard=2,
        use_native=True,
        cache_dir=native_cache,
    )
    idx_f_py, sc_f_py = rabitq_search_packed_topk(
        packed,
        n,
        q,
        64,
        10,
        dim=dim,
        bits_per_dim=bits_per_dim,
        factors=enc.factors,
        proj_mu=enc.proj_mu,
        centroid=centroid,
        filter_codes=filter_codes,
        filter_mode=int(filter_codes[71]),
        years=years,
        min_year=2021,
        max_year=2025,
        hadamard=2,
        use_native=False,
    )
    assert len(idx_f_c) > 0
    assert all(int(filter_codes[i]) == int(filter_codes[71]) for i in idx_f_c)
    assert all(2021 <= int(years[i]) <= 2025 for i in idx_f_c)
    assert np.array_equal(idx_f_c[:5], idx_f_py[:5])
    assert float(np.max(np.abs(sc_f_c[:5] - sc_f_py[:5]))) < 1e-3


def test_rabitq_subspace_encode_and_search_anisotropic(native_cache: Path) -> None:
    rng = np.random.default_rng(31415)
    n, dim, rank = 1500, 256, 8
    mean_dir = _unit_random(rng, 1, dim)[0]
    spectrum = (np.arange(1, dim + 1, dtype=np.float32) ** np.float32(-0.55)).astype(np.float32)
    spectrum[:8] *= np.float32(3.0)
    spectrum = (spectrum / np.float32(np.linalg.norm(spectrum))).astype(np.float32)
    raw = (rng.standard_normal((n, dim)).astype(np.float32) * spectrum[None, :]).astype(np.float32)
    vecs = (np.float32(0.68) * mean_dir[None, :] + np.float32(1.05) * raw).astype(np.float32)
    vecs = (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)).astype(np.float32)

    basis = fit_principal_subspace(vecs, rank=rank)
    assert basis.shape == (rank, dim)
    gram = basis @ basis.T
    assert float(np.max(np.abs(gram - np.eye(rank, dtype=np.float32)))) < 1e-4

    enc_c = encode_rabitq_subspace(vecs, basis, bits_per_dim=1, hadamard=2, use_native=True, cache_dir=native_cache)
    enc_py = encode_rabitq_subspace(vecs, basis, bits_per_dim=1, hadamard=2, use_native=False)
    assert float(np.mean(enc_c.packed_codes == enc_py.packed_codes)) > 0.999
    assert float(np.max(np.abs(enc_c.factors - enc_py.factors))) < 1e-4
    assert int(np.max(np.abs(enc_c.subspace_q14.astype(np.int32) - enc_py.subspace_q14.astype(np.int32)))) <= 1

    q = vecs[100]
    true_cos = vecs @ q
    idx_c, sc_c = rabitq_search_packed_topk(
        enc_c.packed_codes,
        n,
        q,
        n,
        n,
        dim=dim,
        bits_per_dim=1,
        factors=enc_c.factors,
        subspace_q14=enc_c.subspace_q14,
        basis_u=basis,
        hadamard=2,
        use_native=True,
        cache_dir=native_cache,
    )
    idx_py, sc_py = rabitq_search_packed_topk(
        enc_c.packed_codes,
        n,
        q,
        n,
        n,
        dim=dim,
        bits_per_dim=1,
        factors=enc_c.factors,
        subspace_q14=enc_c.subspace_q14,
        basis_u=basis,
        hadamard=2,
        use_native=False,
    )
    assert int(idx_c[0]) == 100
    assert int(idx_py[0]) == 100
    assert abs(float(sc_c[0]) - float(sc_py[0])) < 1e-3
    rmse_sub = float(np.sqrt(np.mean((sc_c - true_cos[idx_c]) ** 2)))

    # Compare against rank-1 centroid RaBitQ on the same anisotropic distribution.
    centroid = vecs.mean(axis=0).astype(np.float32)
    e1 = encode_rabitq_1bit(vecs, centroid=centroid, hadamard=2, cache_dir=native_cache)
    idx1, s1 = rabitq_search_topk(
        e1.codes,
        q,
        n,
        n,
        dim=dim,
        bits_per_dim=1,
        factors=e1.factors,
        proj_mu=e1.proj_mu,
        centroid=centroid,
        hadamard=2,
        cache_dir=native_cache,
    )
    rmse_c1 = float(np.sqrt(np.mean((s1 - true_cos[idx1]) ** 2)))
    assert rmse_sub < 0.015
    assert rmse_sub < rmse_c1 * 0.55


@pytest.mark.parametrize("dim", [128, 256, 512, 768])
def test_rabitq_4bit_split_hierarchical_search(dim: int, native_cache: Path) -> None:
    rng = np.random.default_rng(4000 + dim)
    n = 600
    vecs = _unit_random(rng, n, dim)
    centroid = vecs.mean(axis=0).astype(np.float32)

    enc_c = encode_rabitq_4bit_split(vecs, centroid=centroid, hadamard=2, use_native=True, cache_dir=native_cache)
    enc_py = encode_rabitq_4bit_split(vecs, centroid=centroid, hadamard=2, use_native=False)
    assert float(np.mean(enc_c.packed_hi2 == enc_py.packed_hi2)) > 0.998
    assert float(np.mean(enc_c.lo2_codes == enc_py.lo2_codes)) > 0.998
    assert float(np.median(np.abs(enc_c.f_coarse - enc_py.f_coarse))) < 1e-6
    assert float(np.max(np.abs(enc_c.f_coarse - enc_py.f_coarse))) < 5e-4
    assert float(np.median(np.abs(enc_c.f_fine - enc_py.f_fine))) < 1e-6
    assert float(np.max(np.abs(enc_c.f_fine - enc_py.f_fine))) < 5e-4

    q = vecs[88]
    true_cos = vecs @ q
    idx_c, sc_c = rabitq_search_packed_topk(
        enc_c.packed_hi2,
        n,
        q,
        128,
        20,
        dim=dim,
        bits_per_dim=4,
        factors=enc_c.f_coarse,
        proj_mu=enc_c.proj_mu,
        lo2_codes=enc_c.lo2_codes,
        f_fine=enc_c.f_fine,
        centroid=centroid,
        hadamard=2,
        use_native=True,
        cache_dir=native_cache,
    )
    idx_py, sc_py = rabitq_search_packed_topk(
        enc_c.packed_hi2,
        n,
        q,
        128,
        20,
        dim=dim,
        bits_per_dim=4,
        factors=enc_c.f_coarse,
        proj_mu=enc_c.proj_mu,
        lo2_codes=enc_c.lo2_codes,
        f_fine=enc_c.f_fine,
        centroid=centroid,
        hadamard=2,
        use_native=False,
    )
    assert int(idx_c[0]) == 88
    assert int(idx_py[0]) == 88
    assert abs(float(sc_c[0]) - float(sc_py[0])) < 1e-3
    rmse4 = float(np.sqrt(np.mean((sc_c - true_cos[idx_c]) ** 2)))
    assert rmse4 < 0.012


def test_rabitq_4bit_split_with_subspace(native_cache: Path) -> None:
    rng = np.random.default_rng(4242)
    n, dim, rank = 800, 256, 8
    vecs = _unit_random(rng, n, dim)
    basis = fit_principal_subspace(vecs, rank=rank)
    enc = encode_rabitq_4bit_split(vecs, basis_u=basis, hadamard=2, use_native=True, cache_dir=native_cache)
    assert enc.subspace_q14 is not None
    assert enc.proj_mu is None

    q = vecs[19]
    idx_c, sc_c = rabitq_search_packed_topk(
        enc.packed_hi2,
        n,
        q,
        128,
        10,
        dim=dim,
        bits_per_dim=4,
        factors=enc.f_coarse,
        subspace_q14=enc.subspace_q14,
        lo2_codes=enc.lo2_codes,
        f_fine=enc.f_fine,
        basis_u=basis,
        hadamard=2,
        use_native=True,
        cache_dir=native_cache,
    )
    idx_py, sc_py = rabitq_search_packed_topk(
        enc.packed_hi2,
        n,
        q,
        128,
        10,
        dim=dim,
        bits_per_dim=4,
        factors=enc.f_coarse,
        subspace_q14=enc.subspace_q14,
        lo2_codes=enc.lo2_codes,
        f_fine=enc.f_fine,
        basis_u=basis,
        hadamard=2,
        use_native=False,
    )
    assert int(idx_c[0]) == 19
    assert int(idx_py[0]) == 19
    assert abs(float(sc_c[0]) - 1.0) < 0.015
    assert abs(float(sc_c[0]) - float(sc_py[0])) < 1e-3


@pytest.mark.parametrize(
    ("bits_per_dim", "store_int8", "min_recall"),
    [
        (1, True, 0.95),
        (2, False, 0.72),
        (4, False, 0.90),
    ],
)
def test_ivf_rabitq_index_modes(bits_per_dim: int, store_int8: bool, min_recall: float, native_cache: Path) -> None:
    rng = np.random.default_rng(5000 + bits_per_dim * 10 + int(store_int8))
    n, dim, n_clusters = 4000, 256, 16
    centers = _unit_random(rng, n_clusters, dim)
    assign = rng.integers(0, n_clusters, size=n)
    noise = _unit_random(rng, n, dim)
    corpus = (centers[assign] + np.float32(0.55) * noise).astype(np.float32)
    corpus = (corpus / np.linalg.norm(corpus, axis=1, keepdims=True)).astype(np.float32)

    ivf = IVFRaBitQIndex.build(
        corpus,
        n_lists=n_clusters,
        bits_per_dim=bits_per_dim,
        store_int8=store_int8,
        hadamard=2,
        n_iter=10,
        seed=42,
        cache_dir=native_cache,
    )
    assert ivf.n == n
    assert ivf.bytes_per_vector > 0.0

    # Exact self-hit check + Recall@10 over 20 noisy queries.
    idx0, sc0 = ivf.search(corpus[321], out_k=5, nprobe=6, cand_k=128, cache_dir=native_cache)
    assert int(idx0[0]) == 321
    assert float(sc0[0]) > 0.92

    recalls: list[float] = []
    for qi in range(20):
        q = corpus[qi * 100] + np.float32(0.25) * _unit_random(rng, 1, dim)[0]
        q = (q / np.float32(np.linalg.norm(q))).astype(np.float32)
        sims = corpus @ q
        gt10 = set(np.argsort(-sims)[:10].tolist())
        pred, _ = ivf.search(q, out_k=10, nprobe=6, cand_k=128, cache_dir=native_cache)
        recalls.append(len(gt10 & set(pred.tolist())) / 10.0)
    assert float(np.mean(recalls)) >= min_recall


def test_custom_rotation_seed_c_python_parity_and_legacy_store(tmp_path: Path, native_cache: Path) -> None:
    rng = np.random.default_rng(2027)
    custom_seed = 0xCAFEBABE12345678
    vecs = _unit_random(rng, 64, 256)
    q = vecs[17]

    # 1. seed=None, seed=0, and seed=DEFAULT_ROTATION_SEED must be bit-identical.
    r_none = hadamard_rotate(vecs[0], rounds=2, seed=None)
    r_zero = hadamard_rotate(vecs[0], rounds=2, seed=0)
    r_def = hadamard_rotate(vecs[0], rounds=2, seed=DEFAULT_ROTATION_SEED)
    assert np.array_equal(r_none, r_zero)
    assert np.array_equal(r_none, r_def)

    # 2. Custom seed produces a distinct orthogonal rotation with exact C vs Python parity.
    r_cust_py = hadamard_rotate(vecs[0], rounds=2, seed=custom_seed)
    assert not np.allclose(r_cust_py, r_def)
    lib = load_native_lib(native_cache)
    assert lib is not None
    out_c = np.empty(256, dtype=np.float32)
    v0 = np.ascontiguousarray(vecs[0], dtype=np.float32)
    assert int(lib.hadamard_rotate_seeded_f32(v0.ctypes.data, out_c.ctypes.data, 256, 2, custom_seed)) == 0
    assert float(np.max(np.abs(out_c - r_cust_py))) < 1e-5
    # Thread-local seed must remain untouched after explicit seeded rotation.
    assert int(lib.hadamard_get_thread_seed()) == DEFAULT_ROTATION_SEED

    # 3. Invalid seeds must raise ValueError.
    with pytest.raises(ValueError):
        hadamard_rotate(vecs[0], seed=-1)
    with pytest.raises(ValueError):
        hadamard_rotate(vecs[0], seed=1 << 64)

    # 4. End-to-end RaBitQ 1-bit/2-bit/4-bit-split, fused, and IVF parity with custom seed.
    enc_c = encode_rabitq_1bit(vecs, hadamard=2, seed=custom_seed, use_native=True, cache_dir=native_cache)
    enc_py = encode_rabitq_1bit(vecs, hadamard=2, seed=custom_seed, use_native=False)
    assert np.array_equal(enc_c.codes, enc_py.codes)
    idx_c, sc_c = rabitq_search_topk(
        enc_c.codes,
        q,
        32,
        5,
        dim=256,
        bits_per_dim=1,
        factors=enc_c.factors,
        hadamard=2,
        seed=custom_seed,
        cache_dir=native_cache,
    )
    idx_py, sc_py = rabitq_search_topk(
        enc_c.codes,
        q,
        32,
        5,
        dim=256,
        bits_per_dim=1,
        factors=enc_c.factors,
        hadamard=2,
        seed=custom_seed,
        use_native=False,
    )
    assert int(idx_c[0]) == 17 and int(idx_py[0]) == 17
    assert abs(float(sc_c[0]) - float(sc_py[0])) < 1e-3

    # Legacy 1-round pack_bits_256 + fused_search_topk with custom seed.
    bits_legacy = pack_bits_256(vecs, hadamard=True, seed=custom_seed)
    i8, _ = quantize_int8_256(vecs)
    idx_f, sc_f = fused_search_topk(bits_legacy, i8, q, 32, 5, hadamard=True, seed=custom_seed, cache_dir=native_cache)
    assert int(idx_f[0]) == 17 and float(sc_f[0]) > 0.99

    # IVFRaBitQIndex with custom rotation_seed.
    ivf = IVFRaBitQIndex.build(
        vecs, n_lists=4, bits_per_dim=4, store_int8=False, rotation_seed=custom_seed, cache_dir=native_cache
    )
    idx_ivf, sc_ivf = ivf.search(q, out_k=5, nprobe=4, cand_k=32, cache_dir=native_cache)
    assert int(idx_ivf[0]) == 17 and float(sc_ivf[0]) > 0.97

    # 5. HadamardStore persists rotation_seed and can also open legacy meta.json (without rotation_seed) via seed=.
    store_dir = tmp_path / "seeded_store"
    s1 = HadamardStore(store_dir, dim=256, bits_per_dim=1, store_int8=False, seed=custom_seed)
    try:
        assert s1.add([f"k:{i}" for i in range(64)], vecs) == 64
        assert s1.stats()["rotation_seed"] == custom_seed
        assert s1.search(q, top_k=3)[0]["doc_id"] == "k:17"
    finally:
        s1.close()

    # Reopen without passing seed -> loads persisted rotation_seed from meta.json.
    s2 = HadamardStore(store_dir)
    try:
        assert s2.rotation_seed == custom_seed
        assert s2.search(q, top_k=3)[0]["doc_id"] == "k:17"
    finally:
        s2.close()

    # Simulate a legacy meta.json that lacks "rotation_seed" -> caller passes seed= explicitly.
    meta_file = store_dir / "meta.json"
    import json

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    del meta["rotation_seed"]
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    s3 = HadamardStore(store_dir, seed=custom_seed)
    try:
        assert s3.rotation_seed == custom_seed
        assert s3.search(q, top_k=3)[0]["doc_id"] == "k:17"
    finally:
        s3.close()
