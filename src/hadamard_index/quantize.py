"""Orthogonal Hadamard rotations, 1-bit/2-bit Lloyd-Max RaBitQ encoders, int8 quantization, and subspace projection."""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from hadamard_index._native import (
    DEFAULT_ROTATION_SEED,
    load_native_lib,
    resolve_rotation_seed,
    scoped_native_seed,
)

HADAMARD_ROTATION_TAG = "fwht_d_v1"
HADAMARD_ROTATION_V2_TAG = "fwht_d2_v2"
SUPPORTED_DIMS: tuple[int, ...] = (128, 256, 512, 768, 1024)

# Optimal 2-bit (4-level) Lloyd-Max quantizer for N(0, 1) (Lloyd, IEEE TIT 1982).
LLOYD2_THRESH = np.array([-0.98159883, 0.0, 0.98159883], dtype=np.float32)
LLOYD2_LEVELS = np.array([-1.51041761, -0.45278004, 0.45278004, 1.51041761], dtype=np.float32)

# Optimal 4-bit (16-level) Lloyd-Max quantizer for N(0, 1) + nested top-2-bit coarse centroids.
LLOYD4_THRESH = np.array(
    [
        -2.459242,
        -1.903083,
        -1.493072,
        -1.148772,
        -0.839813,
        -0.550699,
        -0.272674,
        0.0,
        0.272674,
        0.550699,
        0.839813,
        1.148772,
        1.493072,
        1.903083,
        2.459242,
    ],
    dtype=np.float32,
)
LLOYD4_LEVELS = np.array(
    [
        -2.788768,
        -2.129715,
        -1.676451,
        -1.309694,
        -0.987851,
        -0.691775,
        -0.409623,
        -0.135725,
        0.135725,
        0.409623,
        0.691775,
        0.987851,
        1.309694,
        1.676451,
        2.129715,
        2.788768,
    ],
    dtype=np.float32,
)
LLOYD4_COARSE = np.array([-1.646070, -0.514689, 0.514689, 1.646070], dtype=np.float32)

_Q14_SCALE = np.float32(16383.0)
_SPLITMIX_SEED = DEFAULT_ROTATION_SEED
_SIGN_CACHE: dict[tuple[int, int], npt.NDArray[np.float32]] = {}
_PERM_CACHE: dict[int, npt.NDArray[np.int64]] = {}


class RaBitQEncoded(NamedTuple):
    """Encoded RaBitQ representation: quantized codes, unbiased rescaling factors, optional centroid projections."""

    codes: npt.NDArray[np.uint8]
    factors: npt.NDArray[np.float32]
    proj_mu: npt.NDArray[np.float32] | None


class RaBitQSubspaceEncoded(NamedTuple):
    """Rank-r orthogonal subspace + residual RaBitQ representation (pre-transposed FastScan blocks + Q14 projections)."""

    packed_codes: npt.NDArray[np.uint8]
    factors: npt.NDArray[np.float32]
    subspace_q14: npt.NDArray[np.int16]
    basis_u: npt.NDArray[np.float32]
    n: int


class RaBitQ4BitSplitEncoded(NamedTuple):
    """Hierarchical 2+2 = 4-bit Lloyd-Max bit-plane RaBitQ (zero duplicate bits)."""

    packed_hi2: npt.NDArray[np.uint8]
    lo2_codes: npt.NDArray[np.uint8]
    f_coarse: npt.NDArray[np.float32]
    f_fine: npt.NDArray[np.float32]
    proj_mu: npt.NDArray[np.float32] | None
    subspace_q14: npt.NDArray[np.int16] | None
    n: int


def _hadamard_mode(hadamard: bool | int) -> int:
    if isinstance(hadamard, bool):
        return 1 if hadamard else 0
    return max(0, min(2, int(hadamard)))


def _splitmix_signs(count: int, seed: int | None = None) -> npt.NDArray[np.float32]:
    resolved_seed = resolve_rotation_seed(seed)
    key = (count, resolved_seed)
    cached = _SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    mask64 = (1 << 64) - 1
    state = resolved_seed
    out = np.empty(count, dtype=np.float32)
    for j in range(count):
        state = (state + 0x9E3779B97F4A7C15) & mask64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        z = z ^ (z >> 31)
        out[j] = 1.0 if (z & 1) else -1.0
    if len(_SIGN_CACHE) >= 64:
        _SIGN_CACHE.clear()
    _SIGN_CACHE[key] = out
    return out


def _coprime_perm(dim: int) -> npt.NDArray[np.int64]:
    cached = _PERM_CACHE.get(dim)
    if cached is not None:
        return cached
    perm = ((np.arange(dim, dtype=np.int64) * 17 + 5) & (dim - 1)).astype(np.int64)
    _PERM_CACHE[dim] = perm
    return perm


def _fwht_pow2_rows(mat: npt.NDArray[np.float32], dim: int) -> npt.NDArray[np.float32]:
    h = mat
    step = 1
    while step < dim:
        h = h.reshape(-1, dim // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = np.concatenate([a + b, a - b], axis=-1).reshape(-1, dim)
        step *= 2
    return (h * np.float32(1.0 / math.sqrt(float(dim)))).astype(np.float32, copy=False)


def _normalize_and_decompose(
    arr: npt.NDArray[np.float32],
    centroid: npt.NDArray[np.float32] | None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_], npt.NDArray[np.float32] | None]:
    """Unit-normalize rows and optionally apply orthogonal centroid decomposition x = a*u + r."""
    n = int(arr.shape[0])
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    unit = np.zeros_like(arr)
    unit[valid] = arr[valid] / norms[valid]
    if centroid is None:
        return unit, valid, None
    mu_nrm = float(np.linalg.norm(centroid))
    if mu_nrm <= 1e-8:
        return unit, valid, np.zeros(n, dtype=np.float32)
    mu_hat = (centroid / np.float32(mu_nrm)).astype(np.float32)
    proj_mu = (unit @ mu_hat).astype(np.float32)
    res = (unit - proj_mu[:, None] * mu_hat[None, :]).astype(np.float32)
    return res, valid, proj_mu


def hadamard_rotate(
    mat: npt.NDArray[np.float32],
    *,
    rounds: int = 1,
    seed: int | None = None,
) -> npt.NDArray[np.float32]:
    """Apply exact orthogonal Hadamard rotation to rows of shape (..., D), D in {128, 256, 512, 768, 1024}.

    - rounds=0: identity copy.
    - rounds=1 (fwht_d_v1): single-round H_D * D_1 * x.
    - rounds=2 (fwht_d2_v2): two-round H_D * D_2 * Pi * H_D * D_1 * x with coprime permutation
      Pi(j) = (17*j + 5) mod D, breaking Kronecker-block aliasing on anisotropic/Matryoshka vectors.
    - D=768 (rounds>=1): exact 2-stage block-FWHT256 + Householder H_3 cross-block reflection.
    - seed: optional 64-bit SplitMix64 seed (None/0 uses DEFAULT_ROTATION_SEED).
    """
    arr = np.asarray(mat, dtype=np.float32)
    orig_ndim = arr.ndim
    dim = int(arr.shape[-1])
    if dim not in SUPPORTED_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {SUPPORTED_DIMS}")
    resolved_seed = resolve_rotation_seed(seed)
    if rounds <= 0:
        return arr.copy()
    rows = arr.reshape(-1, dim)

    if dim == 768:
        signs_all = _splitmix_signs(1536, resolved_seed)
        h0 = _fwht_pow2_rows((rows * signs_all[:768][None, :]).reshape(-1, 256), 256).reshape(-1, 3, 256)
        mean_term = (np.float32(2.0 / 3.0) * h0.sum(axis=1, keepdims=True)).astype(np.float32)
        h1 = (h0 - mean_term).reshape(-1, 768)
        out = _fwht_pow2_rows((h1 * signs_all[768:][None, :]).reshape(-1, 256), 256).reshape(-1, 768)
    else:
        signs_all = _splitmix_signs(dim * (2 if rounds >= 2 else 1), resolved_seed)
        out = _fwht_pow2_rows(rows * signs_all[:dim][None, :], dim)
        if rounds >= 2:
            out = _fwht_pow2_rows(out[:, _coprime_perm(dim)] * signs_all[dim : dim * 2][None, :], dim)

    return out[0] if orig_ndim == 1 else out


def fwht256_rotate(mat: npt.NDArray[np.float32], *, seed: int | None = None) -> npt.NDArray[np.float32]:
    """Apply normalized 256-point H * D * x transform (fwht_d_v1) to rows of shape (..., 256)."""
    arr = np.asarray(mat, dtype=np.float32)
    if arr.shape[-1] != 256:
        raise ValueError(f"fwht256_rotate requires last axis 256, got {arr.shape[-1]}")
    return hadamard_rotate(arr, rounds=1, seed=seed)


def pack_bits_256(
    mat: npt.NDArray[np.float32],
    *,
    hadamard: bool = True,
    seed: int | None = None,
) -> npt.NDArray[np.uint16]:
    """Pack sign bits of (N, 256) float32 vectors into little-endian uint16[N, 16] (32 bytes/vec)."""
    src = fwht256_rotate(mat, seed=seed) if hadamard else np.asarray(mat, dtype=np.float32)
    return np.packbits((src > 0.0).astype(np.uint8), axis=1, bitorder="little").view(np.uint16)


def encode_rabitq_1bit(
    mat: npt.NDArray[np.float32],
    *,
    centroid: npt.NDArray[np.float32] | None = None,
    hadamard: bool | int = 2,
    seed: int | None = None,
    use_native: bool = True,
    cache_dir: Path | None = None,
) -> RaBitQEncoded:
    """Encode (N, D) vectors into 1-bit RaBitQ codes, unbiased factors, and optional orthogonal centroid projections."""
    arr = np.ascontiguousarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n, dim = int(arr.shape[0]), int(arr.shape[1])
    if dim not in SUPPORTED_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {SUPPORTED_DIMS}")
    resolved_seed = resolve_rotation_seed(seed)
    h_mode = _hadamard_mode(hadamard)
    if n == 0:
        empty_proj = np.empty(0, dtype=np.float32) if centroid is not None else None
        return RaBitQEncoded(np.empty((0, dim // 8), dtype=np.uint8), np.empty(0, dtype=np.float32), empty_proj)

    c_arr = np.ascontiguousarray(centroid, dtype=np.float32).reshape(dim) if centroid is not None else None
    if use_native:
        lib = load_native_lib(cache_dir)
        if lib is not None:
            out_bits = np.empty((n, dim // 8), dtype=np.uint8)
            out_factors = np.empty(n, dtype=np.float32)
            out_proj = np.empty(n, dtype=np.float32) if c_arr is not None else None
            with scoped_native_seed(lib, resolved_seed):
                rc = int(
                    lib.rabitq_encode_1bit(
                        arr.ctypes.data,
                        n,
                        dim,
                        int(c_arr.ctypes.data) if c_arr is not None else 0,
                        h_mode,
                        out_bits.ctypes.data,
                        out_factors.ctypes.data,
                        int(out_proj.ctypes.data) if out_proj is not None else 0,
                    )
                )
            if rc == 0:
                return RaBitQEncoded(out_bits, out_factors, out_proj)

    res, valid, proj_mu = _normalize_and_decompose(arr, c_arr)
    rho_sq = np.sum(res * res, axis=1, dtype=np.float32)
    rot = hadamard_rotate(res, rounds=h_mode, seed=resolved_seed) if h_mode > 0 else res
    bits = np.packbits((rot > 0.0).astype(np.uint8), axis=1, bitorder="little")
    l1 = np.sum(np.abs(rot), axis=1, dtype=np.float32)
    factors = np.where((l1 > 1e-8) & valid, rho_sq / np.maximum(l1, 1e-8), 0.0).astype(np.float32)
    return RaBitQEncoded(bits, factors, proj_mu)


def encode_rabitq_2bit(
    mat: npt.NDArray[np.float32],
    *,
    centroid: npt.NDArray[np.float32] | None = None,
    hadamard: bool | int = 2,
    seed: int | None = None,
    use_native: bool = True,
    cache_dir: Path | None = None,
) -> RaBitQEncoded:
    """Encode (N, D) vectors into 2-bit Lloyd-Max RaBitQ codes, unbiased factors, and optional centroid projections."""
    arr = np.ascontiguousarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n, dim = int(arr.shape[0]), int(arr.shape[1])
    if dim not in SUPPORTED_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {SUPPORTED_DIMS}")
    resolved_seed = resolve_rotation_seed(seed)
    h_mode = _hadamard_mode(hadamard)
    if n == 0:
        empty_proj = np.empty(0, dtype=np.float32) if centroid is not None else None
        return RaBitQEncoded(np.empty((0, dim // 4), dtype=np.uint8), np.empty(0, dtype=np.float32), empty_proj)

    c_arr = np.ascontiguousarray(centroid, dtype=np.float32).reshape(dim) if centroid is not None else None
    if use_native:
        lib = load_native_lib(cache_dir)
        if lib is not None:
            out_codes = np.empty((n, dim // 4), dtype=np.uint8)
            out_factors = np.empty(n, dtype=np.float32)
            out_proj = np.empty(n, dtype=np.float32) if c_arr is not None else None
            with scoped_native_seed(lib, resolved_seed):
                rc = int(
                    lib.rabitq_encode_2bit(
                        arr.ctypes.data,
                        n,
                        dim,
                        int(c_arr.ctypes.data) if c_arr is not None else 0,
                        h_mode,
                        out_codes.ctypes.data,
                        out_factors.ctypes.data,
                        int(out_proj.ctypes.data) if out_proj is not None else 0,
                    )
                )
            if rc == 0:
                return RaBitQEncoded(out_codes, out_factors, out_proj)

    res, valid, proj_mu = _normalize_and_decompose(arr, c_arr)
    rho_sq = np.sum(res * res, axis=1, dtype=np.float32)
    rho = np.sqrt(rho_sq)
    nonzero = valid & (rho > 1e-8)
    rot = hadamard_rotate(res, rounds=h_mode, seed=resolved_seed) if h_mode > 0 else res
    z = np.zeros_like(rot)
    z[nonzero] = rot[nonzero] * (math.sqrt(float(dim)) / rho[nonzero, None])
    q_idx = np.digitize(z, LLOYD2_THRESH).astype(np.uint8)
    q_idx[~nonzero] = 0
    packed = (
        q_idx[:, 0::4]
        | (q_idx[:, 1::4] << np.uint8(2))
        | (q_idx[:, 2::4] << np.uint8(4))
        | (q_idx[:, 3::4] << np.uint8(6))
    ).astype(np.uint8)
    dot_cr = np.sum(LLOYD2_LEVELS[q_idx] * rot, axis=1, dtype=np.float32)
    factors = np.where((np.abs(dot_cr) > 1e-8) & nonzero, rho_sq / np.where(np.abs(dot_cr) > 1e-8, dot_cr, 1.0), 0.0)
    return RaBitQEncoded(packed, factors.astype(np.float32), proj_mu)


def quantize_int8(
    mat: npt.NDArray[np.float32],
    *,
    use_native: bool = True,
    cache_dir: Path | None = None,
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.float32]]:
    """Symmetric per-row int8 quantization of (N, D) float32 vectors (D bytes/vec + 4B scale)."""
    arr = np.ascontiguousarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n, dim = int(arr.shape[0]), int(arr.shape[1])
    if n == 0:
        return np.empty((0, dim), dtype=np.int8), np.empty(0, dtype=np.float32)

    if use_native and dim <= 1024:
        lib = load_native_lib(cache_dir)
        if lib is not None:
            out_i8 = np.empty((n, dim), dtype=np.int8)
            out_scales = np.empty(n, dtype=np.float32)
            if int(lib.quantize_int8_rows(arr.ctypes.data, n, dim, out_i8.ctypes.data, out_scales.ctypes.data)) == 0:
                return out_i8, out_scales

    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
    unit = arr / norms
    scales = np.maximum(np.max(np.abs(unit), axis=1) / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(unit / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def quantize_int8_256(mat: npt.NDArray[np.float32]) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.float32]]:
    """Symmetric per-row int8 quantization of (N, 256) float32 vectors (256 bytes/vec + 4B scale)."""
    return quantize_int8(np.asarray(mat, dtype=np.float32).reshape(-1, 256), use_native=False)


def fit_nuisance_subspace(
    vectors: npt.NDArray[np.float32],
    *,
    rank: int = 8,
    center: bool = False,
) -> npt.NDArray[np.float32]:
    """Fit an orthonormal rank-r nuisance/domain basis U of shape (r, D) via SVD."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("vectors must be a non-empty 2D array of shape (N, D)")
    if rank <= 0:
        raise ValueError("rank must be positive")
    work = arr - arr.mean(axis=0, keepdims=True) if center else arr
    _, _, vt = np.linalg.svd(work, full_matrices=False)
    return np.ascontiguousarray(vt[: min(rank, int(vt.shape[0]))], dtype=np.float32)


def orthogonal_project(
    q_vec: npt.NDArray[np.float32],
    basis: npt.NDArray[np.float32],
    *,
    alpha: float = 0.7,
    orthonormalize: bool = False,
) -> npt.NDArray[np.float32]:
    """Project a query vector orthogonal to a nuisance/domain subspace U of shape (r, D)."""
    q = np.asarray(q_vec, dtype=np.float32)
    u = np.asarray(basis, dtype=np.float32)
    if u.ndim == 1:
        u = u[None, :]
    if orthonormalize:
        q_orth, _ = np.linalg.qr(u.T, mode="reduced")
        u = q_orth.T.astype(np.float32, copy=False)
    proj = q - np.float32(alpha) * ((q @ u.T) @ u)
    nrm = float(np.linalg.norm(proj))
    if nrm <= 1e-8:
        return q
    return np.asarray(proj / nrm, dtype=np.float32)


def fit_principal_subspace(
    vectors: npt.NDArray[np.float32],
    *,
    rank: int = 8,
    max_samples: int = 16_384,
    seed: int = 0,
) -> npt.NDArray[np.float32]:
    """Fit an orthonormal rank-r principal subspace U of shape (r, D) via SVD on a corpus sample."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("vectors must be a non-empty 2D array of shape (N, D)")
    if not (1 <= rank <= 32):
        raise ValueError(f"rank must be in [1, 32], got {rank}")
    n = int(arr.shape[0])
    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        sample = arr[idx]
    else:
        sample = arr
    norms = np.maximum(np.linalg.norm(sample, axis=1, keepdims=True), np.float32(1e-8))
    unit = (sample / norms).astype(np.float32)
    _, _, vt = np.linalg.svd(unit, full_matrices=False)
    return np.ascontiguousarray(vt[: min(rank, int(vt.shape[0]))], dtype=np.float32)


def fastscan_pack_blocks(
    codes: npt.NDArray[np.uint8],
    *,
    use_native: bool = True,
    cache_dir: Path | None = None,
) -> npt.NDArray[np.uint8]:
    """Pre-transpose row-major codes (N, B) into 16-vector SIMD FastScan blocks (ceil(N/16), B, 16)."""
    arr = np.ascontiguousarray(codes, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"codes must be 2D (N, bytes_per_vec), got shape {arr.shape}")
    n, bpv = int(arr.shape[0]), int(arr.shape[1])
    n_blocks = (n + 15) // 16
    if n_blocks == 0:
        return np.empty((0, bpv, 16), dtype=np.uint8)
    if use_native:
        lib = load_native_lib(cache_dir)
        if lib is not None:
            out = np.empty((n_blocks, bpv, 16), dtype=np.uint8)
            if int(lib.fastscan_pack_blocks(arr.ctypes.data, n, bpv, out.ctypes.data)) == 0:
                return out
    pad = n_blocks * 16 - n
    padded = np.pad(arr, ((0, pad), (0, 0)), mode="constant") if pad > 0 else arr
    return np.ascontiguousarray(padded.reshape(n_blocks, 16, bpv).transpose(0, 2, 1))


def encode_rabitq_subspace(
    mat: npt.NDArray[np.float32],
    basis_u: npt.NDArray[np.float32],
    *,
    bits_per_dim: int = 1,
    hadamard: bool | int = 2,
    seed: int | None = None,
    use_native: bool = True,
    cache_dir: Path | None = None,
) -> RaBitQSubspaceEncoded:
    """Encode (N, D) vectors using rank-r orthogonal subspace U + pre-transposed residual RaBitQ."""
    arr = np.ascontiguousarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n, dim = int(arr.shape[0]), int(arr.shape[1])
    if dim not in SUPPORTED_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {SUPPORTED_DIMS}")
    if bits_per_dim not in (1, 2):
        raise ValueError(f"bits_per_dim must be 1 or 2, got {bits_per_dim}")
    resolved_seed = resolve_rotation_seed(seed)
    u = np.ascontiguousarray(basis_u, dtype=np.float32)
    if u.ndim == 1:
        u = u[None, :]
    rank = int(u.shape[0])
    if not (1 <= rank <= 32) or int(u.shape[1]) != dim:
        raise ValueError(f"basis_u must have shape (r, {dim}) with 1 <= r <= 32, got {u.shape}")
    h_mode = _hadamard_mode(hadamard)
    bpv = dim // 8 if bits_per_dim == 1 else dim // 4
    if n == 0:
        return RaBitQSubspaceEncoded(
            np.empty((0, bpv, 16), dtype=np.uint8),
            np.empty(0, dtype=np.float32),
            np.empty((0, rank), dtype=np.int16),
            u,
            0,
        )

    if use_native:
        lib = load_native_lib(cache_dir)
        if lib is not None:
            raw_codes = np.empty((n, bpv), dtype=np.uint8)
            factors = np.empty(n, dtype=np.float32)
            sub_q14 = np.empty((n, rank), dtype=np.int16)
            with scoped_native_seed(lib, resolved_seed):
                rc = int(
                    lib.rabitq_encode_subspace(
                        arr.ctypes.data,
                        n,
                        dim,
                        int(bits_per_dim),
                        u.ctypes.data,
                        rank,
                        h_mode,
                        raw_codes.ctypes.data,
                        factors.ctypes.data,
                        sub_q14.ctypes.data,
                    )
                )
            if rc == 0:
                packed = fastscan_pack_blocks(raw_codes, use_native=True, cache_dir=cache_dir)
                return RaBitQSubspaceEncoded(packed, factors, sub_q14, u, n)

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    unit = np.zeros_like(arr)
    unit[valid] = arr[valid] / norms[valid]
    proj = (unit @ u.T).astype(np.float32)
    sub_q14 = np.clip(np.rint(np.clip(proj, -1.0, 1.0) * _Q14_SCALE), -16383, 16383).astype(np.int16)
    res = (unit - proj @ u).astype(np.float32)
    rho_sq = np.sum(res * res, axis=1, dtype=np.float32)
    rho = np.sqrt(rho_sq)
    nonzero = valid & (rho > 1e-8)
    rot = hadamard_rotate(res, rounds=h_mode, seed=resolved_seed) if h_mode > 0 else res
    if bits_per_dim == 1:
        raw_codes = np.packbits((rot > 0.0).astype(np.uint8), axis=1, bitorder="little")
        l1 = np.sum(np.abs(rot), axis=1, dtype=np.float32)
        factors = np.where((l1 > 1e-8) & nonzero, rho_sq / np.maximum(l1, 1e-8), 0.0).astype(np.float32)
    else:
        z = np.zeros_like(rot)
        z[nonzero] = rot[nonzero] * (math.sqrt(float(dim)) / rho[nonzero, None])
        q_idx = np.digitize(z, LLOYD2_THRESH).astype(np.uint8)
        q_idx[~nonzero] = 0
        raw_codes = (
            q_idx[:, 0::4]
            | (q_idx[:, 1::4] << np.uint8(2))
            | (q_idx[:, 2::4] << np.uint8(4))
            | (q_idx[:, 3::4] << np.uint8(6))
        ).astype(np.uint8)
        dot_cr = np.sum(LLOYD2_LEVELS[q_idx] * rot, axis=1, dtype=np.float32)
        factors = np.where(
            (np.abs(dot_cr) > 1e-8) & nonzero, rho_sq / np.where(np.abs(dot_cr) > 1e-8, dot_cr, 1.0), 0.0
        ).astype(np.float32)
    packed = fastscan_pack_blocks(raw_codes, use_native=False)
    return RaBitQSubspaceEncoded(packed, factors, sub_q14, u, n)


def encode_rabitq_4bit_split(
    mat: npt.NDArray[np.float32],
    *,
    centroid: npt.NDArray[np.float32] | None = None,
    basis_u: npt.NDArray[np.float32] | None = None,
    hadamard: bool | int = 2,
    seed: int | None = None,
    use_native: bool = True,
    cache_dir: Path | None = None,
) -> RaBitQ4BitSplitEncoded:
    """Encode (N, D) vectors into hierarchical 2+2 = 4-bit Lloyd-Max bit-plane RaBitQ (zero duplicate bits)."""
    arr = np.ascontiguousarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n, dim = int(arr.shape[0]), int(arr.shape[1])
    if dim not in SUPPORTED_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {SUPPORTED_DIMS}")
    resolved_seed = resolve_rotation_seed(seed)
    h_mode = _hadamard_mode(hadamard)
    bpv = dim // 4

    u: npt.NDArray[np.float32] | None = None
    rank = 0
    if basis_u is not None:
        u = np.ascontiguousarray(basis_u, dtype=np.float32)
        if u.ndim == 1:
            u = u[None, :]
        rank = int(u.shape[0])
        if not (1 <= rank <= 32) or int(u.shape[1]) != dim:
            raise ValueError(f"basis_u must have shape (r, {dim}) with 1 <= r <= 32, got {u.shape}")
    c_arr = (
        np.ascontiguousarray(centroid, dtype=np.float32).reshape(dim) if (centroid is not None and u is None) else None
    )

    if n == 0:
        return RaBitQ4BitSplitEncoded(
            np.empty((0, bpv, 16), dtype=np.uint8),
            np.empty((0, bpv), dtype=np.uint8),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32) if c_arr is not None else None,
            np.empty((0, rank), dtype=np.int16) if u is not None else None,
            0,
        )

    if use_native:
        lib = load_native_lib(cache_dir)
        if lib is not None:
            hi2 = np.empty((n, bpv), dtype=np.uint8)
            lo2 = np.empty((n, bpv), dtype=np.uint8)
            f_c = np.empty(n, dtype=np.float32)
            f_f = np.empty(n, dtype=np.float32)
            pm = np.empty(n, dtype=np.float32) if c_arr is not None else None
            sq14 = np.empty((n, rank), dtype=np.int16) if u is not None else None
            with scoped_native_seed(lib, resolved_seed):
                rc = int(
                    lib.rabitq_encode_4bit_split(
                        arr.ctypes.data,
                        n,
                        dim,
                        int(c_arr.ctypes.data) if c_arr is not None else 0,
                        int(u.ctypes.data) if u is not None else 0,
                        rank,
                        h_mode,
                        hi2.ctypes.data,
                        lo2.ctypes.data,
                        f_c.ctypes.data,
                        f_f.ctypes.data,
                        int(pm.ctypes.data) if pm is not None else 0,
                        int(sq14.ctypes.data) if sq14 is not None else 0,
                    )
                )
            if rc == 0:
                packed_hi2 = fastscan_pack_blocks(hi2, use_native=True, cache_dir=cache_dir)
                return RaBitQ4BitSplitEncoded(packed_hi2, lo2, f_c, f_f, pm, sq14, n)

    if u is not None:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-8
        unit = np.zeros_like(arr)
        unit[valid] = arr[valid] / norms[valid]
        proj = (unit @ u.T).astype(np.float32)
        sq14_py: npt.NDArray[np.int16] | None = np.clip(
            np.rint(np.clip(proj, -1.0, 1.0) * _Q14_SCALE), -16383, 16383
        ).astype(np.int16)
        res = (unit - proj @ u).astype(np.float32)
        pm_py: npt.NDArray[np.float32] | None = None
    else:
        res, valid, pm_py = _normalize_and_decompose(arr, c_arr)
        sq14_py = None

    rho_sq = np.sum(res * res, axis=1, dtype=np.float32)
    rho = np.sqrt(rho_sq)
    nonzero = valid & (rho > 1e-8)
    rot = hadamard_rotate(res, rounds=h_mode, seed=resolved_seed) if h_mode > 0 else res
    z = np.zeros_like(rot)
    z[nonzero] = rot[nonzero] * (math.sqrt(float(dim)) / rho[nonzero, None])
    q4 = np.digitize(z, LLOYD4_THRESH).astype(np.uint8)
    q4[~nonzero] = 0
    hi_q = (q4 >> np.uint8(2)).astype(np.uint8)
    lo_q = (q4 & np.uint8(3)).astype(np.uint8)
    hi2_raw = (
        hi_q[:, 0::4] | (hi_q[:, 1::4] << np.uint8(2)) | (hi_q[:, 2::4] << np.uint8(4)) | (hi_q[:, 3::4] << np.uint8(6))
    ).astype(np.uint8)
    lo2_raw = (
        lo_q[:, 0::4] | (lo_q[:, 1::4] << np.uint8(2)) | (lo_q[:, 2::4] << np.uint8(4)) | (lo_q[:, 3::4] << np.uint8(6))
    ).astype(np.uint8)
    dot_c = np.sum(LLOYD4_COARSE[hi_q] * rot, axis=1, dtype=np.float32)
    dot_f = np.sum(LLOYD4_LEVELS[q4] * rot, axis=1, dtype=np.float32)
    f_c_py = np.where(
        (np.abs(dot_c) > 1e-8) & nonzero, rho_sq / np.where(np.abs(dot_c) > 1e-8, dot_c, 1.0), 0.0
    ).astype(np.float32)
    f_f_py = np.where(
        (np.abs(dot_f) > 1e-8) & nonzero, rho_sq / np.where(np.abs(dot_f) > 1e-8, dot_f, 1.0), 0.0
    ).astype(np.float32)
    return RaBitQ4BitSplitEncoded(
        fastscan_pack_blocks(hi2_raw, use_native=False), lo2_raw, f_c_py, f_f_py, pm_py, sq14_py, n
    )
