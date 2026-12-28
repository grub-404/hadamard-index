from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from hadamard_index._native import (
    DEFAULT_ROTATION_SEED,
    load_native_lib,
    native_scan_available,
    resolve_rotation_seed,
    scoped_native_seed,
)
from hadamard_index.quantize import (
    HADAMARD_ROTATION_TAG,
    HADAMARD_ROTATION_V2_TAG,
    LLOYD2_LEVELS,
    LLOYD2_THRESH,
    LLOYD4_COARSE,
    LLOYD4_LEVELS,
    LLOYD4_THRESH,
    SUPPORTED_DIMS,
    RaBitQ4BitSplitEncoded,
    RaBitQEncoded,
    RaBitQSubspaceEncoded,
    _hadamard_mode,
    encode_rabitq_1bit,
    encode_rabitq_2bit,
    encode_rabitq_4bit_split,
    encode_rabitq_subspace,
    fastscan_pack_blocks,
    fit_nuisance_subspace,
    fit_principal_subspace,
    fwht256_rotate,
    hadamard_rotate,
    orthogonal_project,
    pack_bits_256,
    quantize_int8,
    quantize_int8_256,
)

__all__ = [
    "DEFAULT_ROTATION_SEED",
    "HADAMARD_ROTATION_TAG",
    "HADAMARD_ROTATION_V2_TAG",
    "LLOYD2_LEVELS",
    "LLOYD2_THRESH",
    "LLOYD4_COARSE",
    "LLOYD4_LEVELS",
    "LLOYD4_THRESH",
    "SUPPORTED_DIMS",
    "RaBitQ4BitSplitEncoded",
    "RaBitQEncoded",
    "RaBitQSubspaceEncoded",
    "build_allow_bitmap",
    "encode_rabitq_1bit",
    "encode_rabitq_2bit",
    "encode_rabitq_4bit_split",
    "encode_rabitq_subspace",
    "fastscan_pack_blocks",
    "fit_nuisance_subspace",
    "fit_principal_subspace",
    "fused_search_topk",
    "fwht256_rotate",
    "hadamard_rotate",
    "hamming_search_topk",
    "load_native_lib",
    "native_scan_available",
    "orthogonal_project",
    "pack_bits_256",
    "quantize_int8",
    "quantize_int8_256",
    "rabitq_search_packed_topk",
    "rabitq_search_topk",
]

_POPCNT16: npt.NDArray[np.uint8] | None = None


def _popcnt16() -> npt.NDArray[np.uint8]:
    global _POPCNT16
    if _POPCNT16 is None:
        _POPCNT16 = np.array([i.bit_count() for i in range(65536)], dtype=np.uint8)
    return _POPCNT16


def _c_ptr(
    arr: npt.NDArray[Any] | None,
    dtype: Any,
    *,
    shape: tuple[int, ...] | None = None,
    min_size: int | None = None,
    name: str = "array",
) -> tuple[npt.NDArray[Any] | None, int]:
    if arr is None:
        return None, 0
    if getattr(arr, "dtype", None) == object:
        raise TypeError(f"{name} must be a numeric array, not dtype=object")
    c_arr = np.ascontiguousarray(arr, dtype=dtype)
    if shape is not None:
        if c_arr.size != int(math.prod(shape)):
            raise ValueError(f"{name} size {c_arr.size} != required shape {shape}")
        c_arr = c_arr.reshape(shape)
    if min_size is not None and c_arr.size < min_size:
        raise ValueError(f"{name} has {c_arr.size} elements, need at least {min_size}")
    return c_arr, int(c_arr.ctypes.data)


def build_allow_bitmap(n: int, allowed_indices: Iterable[int]) -> npt.NDArray[np.uint8]:
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    bitmap = np.zeros((n + 7) // 8, dtype=np.uint8)
    if n == 0:
        return bitmap
    if isinstance(allowed_indices, np.ndarray):
        arr = allowed_indices.reshape(-1)
        valid = arr[(arr >= 0) & (arr < n)].astype(np.int64, copy=False)
        if valid.size:
            np.bitwise_or.at(bitmap, valid >> 3, (np.uint8(1) << (valid & 7).astype(np.uint8)))
        return bitmap
    for idx in allowed_indices:
        iv = int(idx)
        if 0 <= iv < n:
            byte_i = iv >> 3
            bitmap[byte_i] = int(bitmap[byte_i]) | (1 << (iv & 7))
    return bitmap


def _decode_code_dot_numpy(
    codes_u8: npt.NDArray[np.uint8],
    q_rot: npt.NDArray[np.float32],
    dim: int,
    bits_per_dim: int,
) -> npt.NDArray[np.float32]:
    if bits_per_dim == 1:
        unpacked = np.unpackbits(codes_u8, axis=1, bitorder="little")[:, :dim]
        res1: npt.NDArray[np.float32] = np.asarray(
            np.where(unpacked > 0, 1.0, -1.0).astype(np.float32) @ q_rot,
            dtype=np.float32,
        )
        return res1
    n = int(codes_u8.shape[0])
    q_idx = np.empty((n, dim), dtype=np.uint8)
    q_idx[:, 0::4] = codes_u8 & np.uint8(3)
    q_idx[:, 1::4] = (codes_u8 >> np.uint8(2)) & np.uint8(3)
    q_idx[:, 2::4] = (codes_u8 >> np.uint8(4)) & np.uint8(3)
    q_idx[:, 3::4] = (codes_u8 >> np.uint8(6)) & np.uint8(3)
    res2: npt.NDArray[np.float32] = np.asarray(LLOYD2_LEVELS[q_idx] @ q_rot, dtype=np.float32)
    return res2


def _code_filter_mask(filter_codes: npt.NDArray[np.uint8], filter_mode: int) -> npt.NDArray[np.bool_]:
    mask: npt.NDArray[np.bool_]
    if filter_mode == -2:
        mask = (filter_codes == 0) | (filter_codes == 6)
    elif filter_mode == -3:
        mask = filter_codes < 7
    else:
        mask = filter_codes == filter_mode
    return mask


def hamming_search_topk(
    bits: npt.NDArray[np.uint8] | npt.NDArray[np.uint16],
    q_vec: npt.NDArray[np.float32],
    out_k: int,
    *,
    hadamard: bool | int = 1,
    seed: int | None = None,
    filter_codes: npt.NDArray[np.uint8] | None = None,
    filter_mode: int = -1,
    use_native: bool = True,
    cache_dir: Path | None = None,
    scratch: npt.NDArray[np.uint16] | None = None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.uint16]]:

    bits_u8 = np.ascontiguousarray(bits).view(np.uint8)
    n = int(bits.shape[0])
    if n == 0 or out_k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint16)
    filtering = filter_codes is not None and filter_mode != -1
    if filtering and (filter_mode < -3 or filter_mode >= 256):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint16)
    if bits_u8.size < n * 32:
        raise ValueError(f"bits buffer too small: {bits_u8.size} bytes < {n * 32}")
    q_arr = np.asarray(q_vec, dtype=np.float32).reshape(-1)
    if q_arr.size < 256:
        raise ValueError(f"q_vec length {q_arr.size} < 256")
    q_f32 = np.ascontiguousarray(q_arr[:256], dtype=np.float32)
    if not bool(np.all(np.isfinite(q_f32))):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint16)
    resolved_seed = resolve_rotation_seed(seed)
    h_mode = _hadamard_mode(hadamard)
    q_for_bits = hadamard_rotate(q_f32, rounds=h_mode, seed=resolved_seed) if h_mode > 0 else q_f32
    q_u8 = np.packbits((q_for_bits > 0.0).astype(np.uint8), bitorder="little")

    if use_native:
        lib = load_native_lib(cache_dir)
        if lib is not None:
            _fc, fc_ptr = _c_ptr(
                filter_codes if filter_mode != -1 else None,
                np.uint8,
                min_size=n,
                name="filter_codes",
            )
            scratch_ptr = (
                int(scratch.ctypes.data)
                if scratch is not None
                and scratch.dtype == np.uint16
                and scratch.flags.c_contiguous
                and scratch.size >= n
                else 0
            )
            want = min(out_k, n)
            out_idx = np.empty(want, dtype=np.int64)
            out_dist = np.empty(want, dtype=np.uint16)
            written = int(
                lib.hamming_topk_u64(
                    bits_u8.ctypes.data,
                    fc_ptr,
                    n,
                    q_u8.ctypes.data,
                    int(filter_mode),
                    int(want),
                    out_idx.ctypes.data,
                    out_dist.ctypes.data,
                    scratch_ptr,
                )
            )
            return out_idx[:written], out_dist[:written]

    bits_u16 = bits_u8.reshape(n, 32).view(np.uint16)
    q_u16 = q_u8.view(np.uint16)
    pool = (
        np.flatnonzero(_code_filter_mask(filter_codes, filter_mode))
        if filter_codes is not None and filtering
        else np.arange(n, dtype=np.int64)
    )
    if len(pool) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint16)
    dists = _popcnt16()[np.bitwise_xor(bits_u16[pool], q_u16)].sum(axis=1, dtype=np.uint16)
    want = min(out_k, len(pool))
    ord_idx = np.argsort(dists)[:want]
    return pool[ord_idx].astype(np.int64, copy=False), dists[ord_idx].astype(np.uint16, copy=False)


def rabitq_search_topk(
    codes: npt.NDArray[np.uint8] | npt.NDArray[np.uint16],
    q_vec: npt.NDArray[np.float32],
    cand_k: int,
    out_k: int,
    *,
    dim: int = 256,
    bits_per_dim: int = 1,
    factors: npt.NDArray[np.float32] | None = None,
    proj_mu: npt.NDArray[np.float32] | None = None,
    int8_vecs: npt.NDArray[np.int8] | None = None,
    centroid: npt.NDArray[np.float32] | None = None,
    filter_codes: npt.NDArray[np.uint8] | None = None,
    filter_mode: int = -1,
    years: npt.NDArray[np.int16] | None = None,
    min_year: int = 0,
    max_year: int = 0,
    hadamard: bool | int = 2,
    seed: int | None = None,
    use_native: bool = True,
    cache_dir: Path | None = None,
    scratch: npt.NDArray[np.uint16] | None = None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:

    if dim not in SUPPORTED_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {SUPPORTED_DIMS}")
    if bits_per_dim not in (1, 2):
        raise ValueError(f"bits_per_dim must be 1 or 2, got {bits_per_dim}")
    if centroid is not None and proj_mu is None:
        raise ValueError("centroid requires proj_mu")
    resolved_seed = resolve_rotation_seed(seed)
    n = int(codes.shape[0])
    if n == 0 or cand_k <= 0 or out_k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    h_mode = _hadamard_mode(hadamard)
    bytes_per_vec = dim // 8 if bits_per_dim == 1 else dim // 4
    codes_raw = np.ascontiguousarray(codes).view(np.uint8)
    if codes_raw.size != n * bytes_per_vec:
        raise ValueError(f"codes byte size {codes_raw.size} != n * bytes_per_vec ({n * bytes_per_vec})")
    codes_u8 = codes_raw.reshape(n, bytes_per_vec)
    q_arr = np.asarray(q_vec, dtype=np.float32).reshape(-1)
    if q_arr.size < dim:
        raise ValueError(f"q_vec length {q_arr.size} < dim {dim}")
    q_f32 = np.ascontiguousarray(q_arr[:dim], dtype=np.float32)
    if not bool(np.all(np.isfinite(q_f32))):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    q_norm = float(np.linalg.norm(q_f32))
    if not math.isfinite(q_norm) or q_norm <= 1e-8:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    q_unit = (q_f32 / q_norm).astype(np.float32, copy=False)

    if use_native:
        lib = load_native_lib(cache_dir)
        if lib is not None:
            _fac, factors_ptr = _c_ptr(factors, np.float32, min_size=n, name="factors")
            _pm, proj_ptr = _c_ptr(proj_mu, np.float32, min_size=n, name="proj_mu")
            _i8, i8_ptr = _c_ptr(int8_vecs, np.int8, min_size=n * dim, name="int8_vecs")
            _cen, centroid_ptr = _c_ptr(centroid, np.float32, shape=(dim,), name="centroid")
            _fc, fc_ptr = _c_ptr(
                filter_codes if filter_mode != -1 else None,
                np.uint8,
                min_size=n,
                name="filter_codes",
            )
            _yr, years_ptr = _c_ptr(
                years if (min_year > 0 or max_year > 0) else None,
                np.int16,
                min_size=n,
                name="years",
            )
            scratch_ptr = (
                int(scratch.ctypes.data)
                if scratch is not None
                and scratch.dtype == np.uint16
                and scratch.flags.c_contiguous
                and scratch.size >= n
                else 0
            )
            want_c = min(cand_k, n)
            want_out = min(out_k, want_c)
            out_idx = np.empty(want_out, dtype=np.int64)
            out_score = np.empty(want_out, dtype=np.float32)
            with scoped_native_seed(lib, resolved_seed):
                written = int(
                    lib.rabitq_search_topk(
                        codes_u8.ctypes.data,
                        factors_ptr,
                        proj_ptr,
                        i8_ptr,
                        fc_ptr,
                        years_ptr,
                        n,
                        dim,
                        int(bits_per_dim),
                        q_unit.ctypes.data,
                        centroid_ptr,
                        int(filter_mode),
                        int(min_year),
                        int(max_year),
                        h_mode,
                        int(want_c),
                        int(want_out),
                        out_idx.ctypes.data,
                        out_score.ctypes.data,
                        scratch_ptr,
                    )
                )
            return out_idx[:written], out_score[:written]

    mask = np.ones(n, dtype=np.bool_)
    if filter_codes is not None and filter_mode != -1:
        mask &= _code_filter_mask(filter_codes, filter_mode)
    if years is not None and (min_year > 0 or max_year > 0):
        mask &= years > 0
        if min_year > 0:
            mask &= years >= min_year
        if max_year > 0:
            mask &= years <= max_year
    pool = np.arange(n, dtype=np.int64) if bool(mask.all()) else np.flatnonzero(mask)
    if len(pool) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    q_for_rot = q_unit
    base_vec = np.zeros(len(pool), dtype=np.float32)
    if centroid is not None and proj_mu is not None:
        c_arr = centroid.reshape(dim).astype(np.float32)
        mu_nrm = float(np.linalg.norm(c_arr))
        if mu_nrm > 1e-8:
            mu_hat = (c_arr / np.float32(mu_nrm)).astype(np.float32)
            b_q = float(np.dot(q_unit, mu_hat))
            q_for_rot = (q_unit - np.float32(b_q) * mu_hat).astype(np.float32)
            base_vec = (proj_mu[pool] * np.float32(b_q)).astype(np.float32)

    q_rot = hadamard_rotate(q_for_rot, rounds=h_mode, seed=resolved_seed) if h_mode > 0 else q_for_rot
    dots = _decode_code_dot_numpy(codes_u8[pool], q_rot, dim, bits_per_dim)
    if factors is not None:
        stage1 = (base_vec + factors[pool] * dots).astype(np.float32)
    else:
        default_scale = np.float32(
            1.25331414 / math.sqrt(float(dim)) if bits_per_dim == 1 else 1.0 / (0.88253 * math.sqrt(float(dim)))
        )
        stage1 = (base_vec + default_scale * dots).astype(np.float32)

    want_c = min(cand_k, len(pool))
    top_local = np.argpartition(-stage1, want_c - 1)[:want_c]
    cand_idx = pool[top_local]

    if int8_vecs is not None:
        vecs = int8_vecs[cand_idx].astype(np.float32)
        norms = np.maximum(np.linalg.norm(vecs, axis=1), 1e-8)
        final_scores = ((vecs @ q_unit) / norms).astype(np.float32, copy=False)
    else:
        final_scores = stage1[top_local].astype(np.float32, copy=False)

    want = min(out_k, len(cand_idx))
    ord_idx = np.argsort(-final_scores)[:want]
    return cand_idx[ord_idx].astype(np.int64, copy=False), final_scores[ord_idx].astype(np.float32, copy=False)


def rabitq_search_packed_topk(
    packed_codes: npt.NDArray[np.uint8],
    n: int,
    q_vec: npt.NDArray[np.float32],
    cand_k: int,
    out_k: int,
    *,
    dim: int = 256,
    bits_per_dim: int = 1,
    factors: npt.NDArray[np.float32] | None = None,
    proj_mu: npt.NDArray[np.float32] | None = None,
    subspace_q14: npt.NDArray[np.int16] | None = None,
    lo2_codes: npt.NDArray[np.uint8] | None = None,
    f_fine: npt.NDArray[np.float32] | None = None,
    int8_vecs: npt.NDArray[np.int8] | None = None,
    centroid: npt.NDArray[np.float32] | None = None,
    basis_u: npt.NDArray[np.float32] | None = None,
    filter_codes: npt.NDArray[np.uint8] | None = None,
    filter_mode: int = -1,
    years: npt.NDArray[np.int16] | None = None,
    min_year: int = 0,
    max_year: int = 0,
    allow_bitmap: npt.NDArray[np.uint8] | None = None,
    type_bits: npt.NDArray[np.uint32] | None = None,
    type_mask: int = 0,
    dates: npt.NDArray[np.int32] | None = None,
    min_date: int = 0,
    max_date: int = 0,
    hadamard: bool | int = 2,
    seed: int | None = None,
    use_native: bool = True,
    cache_dir: Path | None = None,
    scratch: npt.NDArray[np.uint16] | None = None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:

    if dim not in SUPPORTED_DIMS:
        raise ValueError(f"Unsupported dimension {dim}; expected one of {SUPPORTED_DIMS}")
    if bits_per_dim not in (1, 2, 4):
        raise ValueError(f"bits_per_dim must be 1, 2, or 4, got {bits_per_dim}")
    if centroid is not None and proj_mu is None:
        raise ValueError("centroid requires proj_mu")
    if isinstance(type_mask, bool) or not (0 <= int(type_mask) <= 0xFFFFFFFF):
        raise ValueError(f"type_mask must be a uint32 integer, got {type_mask!r}")
    if isinstance(min_date, bool) or not (-2147483648 <= int(min_date) <= 2147483647):
        raise ValueError(f"min_date must be an int32 integer, got {min_date!r}")
    if isinstance(max_date, bool) or not (-2147483648 <= int(max_date) <= 2147483647):
        raise ValueError(f"max_date must be an int32 integer, got {max_date!r}")
    resolved_seed = resolve_rotation_seed(seed)
    if n <= 0 or cand_k <= 0 or out_k <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    t_mask = int(type_mask)
    d_min = int(min_date)
    d_max = int(max_date)
    use_general = (
        allow_bitmap is not None
        or (type_bits is not None and t_mask != 0)
        or (dates is not None and (d_min != 0 or d_max != 0))
    )
    use_legacy = (filter_codes is not None and filter_mode != -1) or (
        years is not None and (min_year > 0 or max_year > 0)
    )
    bmp_bytes = (n + 7) // 8

    h_mode = _hadamard_mode(hadamard)
    stage1_bits = 1 if bits_per_dim == 1 else 2
    bpv = dim // 8 if stage1_bits == 1 else dim // 4
    n_blocks = (n + 15) // 16
    packed_c = np.ascontiguousarray(packed_codes, dtype=np.uint8)
    req_packed = n_blocks * bpv * 16
    if packed_c.size < req_packed:
        raise ValueError(f"packed_codes size {packed_c.size} < required {req_packed}")
    packed_c = packed_c[:req_packed]
    q_arr = np.asarray(q_vec, dtype=np.float32).reshape(-1)
    if q_arr.size < dim:
        raise ValueError(f"q_vec length {q_arr.size} < dim {dim}")
    q_f32 = np.ascontiguousarray(q_arr[:dim], dtype=np.float32)
    if not bool(np.all(np.isfinite(q_f32))):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    q_norm = float(np.linalg.norm(q_f32))
    if not math.isfinite(q_norm) or q_norm <= 1e-8:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    q_unit = (q_f32 / q_norm).astype(np.float32, copy=False)

    rank = 0
    basis_c: npt.NDArray[np.float32] | None = None
    if basis_u is not None and subspace_q14 is not None:
        basis_c = np.ascontiguousarray(basis_u, dtype=np.float32)
        if basis_c.ndim == 1:
            basis_c = basis_c[None, :]
        if basis_c.ndim != 2 or basis_c.shape[1] != dim:
            raise ValueError(f"basis_u shape {basis_c.shape} incompatible with dim {dim}")
        rank = int(basis_c.shape[0])
        if not (1 <= rank <= 32):
            raise ValueError(f"basis_u rank must be in [1, 32], got {rank}")

    if use_native:
        lib = load_native_lib(cache_dir)
        if lib is not None:
            _fac, factors_ptr = _c_ptr(factors, np.float32, min_size=n, name="factors")
            _pm, proj_ptr = _c_ptr(proj_mu, np.float32, min_size=n, name="proj_mu")
            _sq, sq_ptr = _c_ptr(
                subspace_q14 if rank > 0 else None,
                np.int16,
                min_size=n * rank if rank > 0 else None,
                name="subspace_q14",
            )
            _lo2, lo2_ptr = _c_ptr(lo2_codes, np.uint8, min_size=n * bpv, name="lo2_codes")
            _ff, ff_ptr = _c_ptr(f_fine, np.float32, min_size=n, name="f_fine")
            _i8, i8_ptr = _c_ptr(int8_vecs, np.int8, min_size=n * dim, name="int8_vecs")
            _cen, centroid_ptr = _c_ptr(centroid if rank == 0 else None, np.float32, shape=(dim,), name="centroid")
            _bu, bu_ptr = _c_ptr(basis_c, np.float32, shape=(rank, dim) if rank > 0 else None, name="basis_u")
            scratch_ptr = (
                int(scratch.ctypes.data)
                if scratch is not None
                and scratch.dtype == np.uint16
                and scratch.flags.c_contiguous
                and scratch.size >= n
                else 0
            )
            want_c = min(cand_k, n)
            want_out = min(out_k, want_c)
            out_idx = np.empty(want_out, dtype=np.int64)
            out_score = np.empty(want_out, dtype=np.float32)

            if use_general:
                eff_bmp = allow_bitmap
                if use_legacy:
                    lmask = np.ones(n, dtype=np.bool_)
                    if filter_codes is not None and filter_mode != -1:
                        if filter_mode < -3 or filter_mode >= 256:
                            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
                        lmask &= _code_filter_mask(np.ascontiguousarray(filter_codes, dtype=np.uint8)[:n], filter_mode)
                    if years is not None and (min_year > 0 or max_year > 0):
                        yr_c = np.ascontiguousarray(years, dtype=np.int16)[:n]
                        lmask &= yr_c > 0
                        if min_year > 0:
                            lmask &= yr_c >= min_year
                        if max_year > 0:
                            lmask &= yr_c <= max_year
                    legacy_bmp = np.packbits(lmask.astype(np.uint8), bitorder="little")
                    if eff_bmp is not None:
                        _eb, _ = _c_ptr(eff_bmp, np.uint8, min_size=bmp_bytes, name="allow_bitmap")
                        assert _eb is not None
                        eff_bmp = np.bitwise_and(_eb[:bmp_bytes], legacy_bmp[:bmp_bytes])
                    else:
                        eff_bmp = legacy_bmp
                _bmp, bmp_ptr = _c_ptr(eff_bmp, np.uint8, min_size=bmp_bytes, name="allow_bitmap")
                _tb, tb_ptr = _c_ptr(
                    type_bits if t_mask != 0 else None,
                    np.uint32,
                    min_size=n,
                    name="type_bits",
                )
                _dt, dt_ptr = _c_ptr(
                    dates if (d_min != 0 or d_max != 0) else None,
                    np.int32,
                    min_size=n,
                    name="dates",
                )
                with scoped_native_seed(lib, resolved_seed):
                    written = int(
                        lib.rabitq_search_packed_filtered_topk(
                            packed_c.ctypes.data,
                            factors_ptr,
                            proj_ptr,
                            sq_ptr,
                            lo2_ptr,
                            ff_ptr,
                            i8_ptr,
                            bmp_ptr,
                            tb_ptr,
                            dt_ptr,
                            n,
                            dim,
                            int(bits_per_dim),
                            q_unit.ctypes.data,
                            centroid_ptr,
                            bu_ptr,
                            rank,
                            t_mask,
                            d_min,
                            d_max,
                            h_mode,
                            int(want_c),
                            int(want_out),
                            out_idx.ctypes.data,
                            out_score.ctypes.data,
                            scratch_ptr,
                        )
                    )
                return out_idx[:written], out_score[:written]

            _fc, fc_ptr = _c_ptr(
                filter_codes if filter_mode != -1 else None,
                np.uint8,
                min_size=n,
                name="filter_codes",
            )
            _yr, years_ptr = _c_ptr(
                years if (min_year > 0 or max_year > 0) else None,
                np.int16,
                min_size=n,
                name="years",
            )
            with scoped_native_seed(lib, resolved_seed):
                written = int(
                    lib.rabitq_search_packed_topk(
                        packed_c.ctypes.data,
                        factors_ptr,
                        proj_ptr,
                        sq_ptr,
                        lo2_ptr,
                        ff_ptr,
                        i8_ptr,
                        fc_ptr,
                        years_ptr,
                        n,
                        dim,
                        int(bits_per_dim),
                        q_unit.ctypes.data,
                        centroid_ptr,
                        bu_ptr,
                        rank,
                        int(filter_mode),
                        int(min_year),
                        int(max_year),
                        h_mode,
                        int(want_c),
                        int(want_out),
                        out_idx.ctypes.data,
                        out_score.ctypes.data,
                        scratch_ptr,
                    )
                )
            return out_idx[:written], out_score[:written]

    mask = np.ones(n, dtype=np.bool_)
    if allow_bitmap is not None:
        bmp_c = np.ascontiguousarray(allow_bitmap, dtype=np.uint8).reshape(-1)
        if bmp_c.size < bmp_bytes:
            raise ValueError(f"allow_bitmap size {bmp_c.size} < required {bmp_bytes}")
        mask &= np.unpackbits(bmp_c[:bmp_bytes], bitorder="little")[:n].astype(np.bool_)
    if filter_codes is not None and filter_mode != -1:
        if filter_mode < -3 or filter_mode >= 256:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        mask &= _code_filter_mask(np.ascontiguousarray(filter_codes, dtype=np.uint8)[:n], filter_mode)
    if years is not None and (min_year > 0 or max_year > 0):
        yr_c = np.ascontiguousarray(years, dtype=np.int16)[:n]
        mask &= yr_c > 0
        if min_year > 0:
            mask &= yr_c >= min_year
        if max_year > 0:
            mask &= yr_c <= max_year
    if type_bits is not None and t_mask != 0:
        tb_c = np.ascontiguousarray(type_bits, dtype=np.uint32).reshape(-1)
        if tb_c.size < n:
            raise ValueError(f"type_bits size {tb_c.size} < required {n}")
        mask &= (tb_c[:n] & np.uint32(t_mask)) != 0
    if dates is not None and (d_min != 0 or d_max != 0):
        dt_c = np.ascontiguousarray(dates, dtype=np.int32).reshape(-1)
        if dt_c.size < n:
            raise ValueError(f"dates size {dt_c.size} < required {n}")
        dt_slice = dt_c[:n]
        mask &= dt_slice != 0
        if d_min != 0:
            mask &= dt_slice >= d_min
        if d_max != 0:
            mask &= dt_slice <= d_max
    pool = np.arange(n, dtype=np.int64) if bool(mask.all()) else np.flatnonzero(mask)
    if len(pool) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    n_blocks = (n + 15) // 16
    row_codes = packed_c.reshape(n_blocks, bpv, 16).transpose(0, 2, 1).reshape(n_blocks * 16, bpv)[:n]
    pool_codes = row_codes[pool]
    q_for_rot = q_unit
    base_vec = np.zeros(len(pool), dtype=np.float32)
    if rank > 0 and basis_c is not None and subspace_q14 is not None:
        bq = (basis_c @ q_unit).astype(np.float32)
        q_for_rot = (q_unit - bq @ basis_c).astype(np.float32)
        base_vec = ((subspace_q14[pool].astype(np.float32) / np.float32(16383.0)) @ bq).astype(np.float32)
    elif centroid is not None and proj_mu is not None:
        c_arr = centroid.reshape(dim).astype(np.float32)
        mu_nrm = float(np.linalg.norm(c_arr))
        if mu_nrm > 1e-8:
            mu_hat = (c_arr / np.float32(mu_nrm)).astype(np.float32)
            b_q = float(np.dot(q_unit, mu_hat))
            q_for_rot = (q_unit - np.float32(b_q) * mu_hat).astype(np.float32)
            base_vec = (proj_mu[pool] * np.float32(b_q)).astype(np.float32)

    q_rot = hadamard_rotate(q_for_rot, rounds=h_mode, seed=resolved_seed) if h_mode > 0 else q_for_rot
    if stage1_bits == 1:
        dots = _decode_code_dot_numpy(pool_codes, q_rot, dim, 1)
    else:
        levels2 = LLOYD4_COARSE if bits_per_dim == 4 else LLOYD2_LEVELS
        q_idx = np.empty((len(pool), dim), dtype=np.uint8)
        q_idx[:, 0::4] = pool_codes & np.uint8(3)
        q_idx[:, 1::4] = (pool_codes >> np.uint8(2)) & np.uint8(3)
        q_idx[:, 2::4] = (pool_codes >> np.uint8(4)) & np.uint8(3)
        q_idx[:, 3::4] = (pool_codes >> np.uint8(6)) & np.uint8(3)
        dots = (levels2[q_idx] @ q_rot).astype(np.float32, copy=False)

    if factors is not None:
        stage1 = (base_vec + factors[pool] * dots).astype(np.float32)
    else:
        default_scale = np.float32(
            1.25331414 / math.sqrt(float(dim)) if stage1_bits == 1 else 1.0 / (0.88253 * math.sqrt(float(dim)))
        )
        stage1 = (base_vec + default_scale * dots).astype(np.float32)

    want_c = min(cand_k, len(pool))
    top_local = np.argpartition(-stage1, want_c - 1)[:want_c]
    cand_idx = pool[top_local]
    if int8_vecs is not None:
        vecs = int8_vecs[cand_idx].astype(np.float32)
        norms = np.maximum(np.linalg.norm(vecs, axis=1), 1e-8)
        final_scores = ((vecs @ q_unit) / norms).astype(np.float32, copy=False)
    elif bits_per_dim == 4 and lo2_codes is not None and f_fine is not None:
        hi_c = row_codes[cand_idx]
        lo_c = lo2_codes[cand_idx]
        q4 = np.empty((len(cand_idx), dim), dtype=np.uint8)
        for lane in range(4):
            sh = np.uint8(lane * 2)
            q4[:, lane::4] = (((hi_c >> sh) & np.uint8(3)) << np.uint8(2)) | ((lo_c >> sh) & np.uint8(3))
        dots4 = (LLOYD4_LEVELS[q4] @ q_rot).astype(np.float32)
        final_scores = (base_vec[top_local] + f_fine[cand_idx] * dots4).astype(np.float32)
    else:
        final_scores = stage1[top_local].astype(np.float32, copy=False)

    want = min(out_k, len(cand_idx))
    ord_idx = np.argsort(-final_scores)[:want]
    return cand_idx[ord_idx].astype(np.int64, copy=False), final_scores[ord_idx].astype(np.float32, copy=False)


def fused_search_topk(
    bits: npt.NDArray[np.uint16],
    int8_vecs: npt.NDArray[np.int8],
    q_vec: npt.NDArray[np.float32],
    cand_k: int,
    out_k: int,
    *,
    codes: npt.NDArray[np.uint8] | None = None,
    filter_mode: int = -1,
    years: npt.NDArray[np.int16] | None = None,
    min_year: int = 0,
    max_year: int = 0,
    hadamard: bool = True,
    seed: int | None = None,
    use_native: bool = True,
    cache_dir: Path | None = None,
    scratch: npt.NDArray[np.uint16] | None = None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:

    return rabitq_search_topk(
        bits,
        q_vec,
        cand_k,
        out_k,
        dim=256,
        bits_per_dim=1,
        factors=None,
        proj_mu=None,
        int8_vecs=int8_vecs,
        centroid=None,
        filter_codes=codes,
        filter_mode=filter_mode,
        years=years,
        min_year=min_year,
        max_year=max_year,
        hadamard=1 if hadamard else 0,
        seed=seed,
        use_native=use_native,
        cache_dir=cache_dir,
        scratch=scratch,
    )
