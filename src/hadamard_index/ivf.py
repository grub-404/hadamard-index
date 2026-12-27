"""Multi-centroid IVF-RaBitQ index with local orthogonal cluster decomposition & pre-transposed NEON FastScan."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from hadamard_index._native import (
    DEFAULT_ROTATION_SEED,
    load_native_lib,
    resolve_rotation_seed,
    scoped_native_seed,
)
from hadamard_index.quantize import (
    SUPPORTED_DIMS,
    _hadamard_mode,
    encode_rabitq_1bit,
    encode_rabitq_2bit,
    encode_rabitq_4bit_split,
    fastscan_pack_blocks,
    quantize_int8,
)


def fit_spherical_kmeans(
    vectors: npt.NDArray[np.float32],
    *,
    n_lists: int = 128,
    n_iter: int = 15,
    max_train: int = 65_536,
    seed: int = 42,
) -> npt.NDArray[np.float32]:
    """Fit unit-norm spherical k-means centroids (n_lists, D) with k-means++ initialization."""
    arr = np.asarray(vectors, dtype=np.float32)
    n, dim = int(arr.shape[0]), int(arr.shape[1])
    k = min(max(1, n_lists), n)
    rng = np.random.default_rng(seed)

    if n > max_train:
        train_idx = rng.choice(n, size=max_train, replace=False)
        train = arr[train_idx]
    else:
        train = arr
    norms = np.maximum(np.linalg.norm(train, axis=1, keepdims=True), np.float32(1e-8))
    train_u = (train / norms).astype(np.float32)
    m = int(train_u.shape[0])

    # Spherical k-means++ seeding (fast batched cosine distance sampling).
    centroids = np.empty((k, dim), dtype=np.float32)
    first = int(rng.integers(0, m))
    centroids[0] = train_u[first]
    best_sim = (train_u @ centroids[0]).astype(np.float32)
    for c in range(1, k):
        dist = np.maximum(np.float32(1.0) - best_sim, np.float32(0.0)).astype(np.float64)
        total = float(dist.sum())
        if total <= 1e-12:
            pick = int(rng.integers(0, m))
        else:
            probs = dist / total
            pick = int(rng.choice(m, p=probs))
        centroids[c] = train_u[pick]
        sim_c = (train_u @ centroids[c]).astype(np.float32)
        best_sim = np.maximum(best_sim, sim_c)

    # Lloyd spherical k-means iterations.
    for _ in range(n_iter):
        sims = train_u @ centroids.T
        labels = np.argmax(sims, axis=1)
        new_c = np.zeros((k, dim), dtype=np.float32)
        np.add.at(new_c, labels, train_u)
        c_norms = np.linalg.norm(new_c, axis=1, keepdims=True)
        empty = c_norms[:, 0] <= 1e-8
        if bool(empty.any()):
            n_empty = int(empty.sum())
            new_c[empty] = train_u[rng.integers(0, m, size=n_empty)]
            c_norms = np.linalg.norm(new_c, axis=1, keepdims=True)
        centroids = (new_c / np.maximum(c_norms, np.float32(1e-8))).astype(np.float32)

    return np.ascontiguousarray(centroids, dtype=np.float32)


@dataclass
class IVFRaBitQIndex:
    """In-memory multi-centroid IVF-RaBitQ index with pre-transposed 16-vector NEON FastScan lists."""

    centroids: npt.NDArray[np.float32]
    list_offsets: npt.NDArray[np.uint64]
    list_packed_byte_offsets: npt.NDArray[np.uint64]
    orig_ids: npt.NDArray[np.int64]
    packed_codes: npt.NDArray[np.uint8]
    factors: npt.NDArray[np.float32]
    proj_mu: npt.NDArray[np.float32]
    lo2_codes: npt.NDArray[np.uint8] | None
    f_fine: npt.NDArray[np.float32] | None
    int8_vecs: npt.NDArray[np.int8] | None
    dim: int
    bits_per_dim: int
    hadamard: int
    n: int
    rotation_seed: int = DEFAULT_ROTATION_SEED

    @classmethod
    def build(
        cls,
        vectors: npt.NDArray[np.float32],
        *,
        n_lists: int = 128,
        bits_per_dim: int = 1,
        store_int8: bool = True,
        hadamard: bool | int = 2,
        rotation_seed: int | None = None,
        n_iter: int = 15,
        seed: int = 42,
        cache_dir: Path | None = None,
    ) -> IVFRaBitQIndex:
        """Build an IVF-RaBitQ index with local cluster centroid orthogonal decomposition."""
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("vectors must be a non-empty 2D float32 array")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("vectors must contain only finite float32 values")
        n, dim = int(arr.shape[0]), int(arr.shape[1])
        if dim not in SUPPORTED_DIMS:
            raise ValueError(f"Unsupported dim {dim}; expected one of {SUPPORTED_DIMS}")
        if bits_per_dim not in (1, 2, 4):
            raise ValueError(f"bits_per_dim must be 1, 2, or 4, got {bits_per_dim}")
        h_mode = _hadamard_mode(hadamard)
        rot_seed = resolve_rotation_seed(rotation_seed)

        norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), np.float32(1e-8))
        unit = (arr / norms).astype(np.float32)
        centroids = fit_spherical_kmeans(unit, n_lists=n_lists, n_iter=n_iter, seed=seed)
        k = int(centroids.shape[0])

        # Assign every vector to its nearest spherical centroid in chunks (low peak RAM).
        labels = np.empty(n, dtype=np.int32)
        chunk = 32_768
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            labels[s:e] = np.argmax(unit[s:e] @ centroids.T, axis=1).astype(np.int32)

        order = np.argsort(labels, kind="stable").astype(np.int64)
        counts = np.bincount(labels, minlength=k).astype(np.uint64)
        list_offsets = np.zeros(k + 1, dtype=np.uint64)
        list_offsets[1:] = np.cumsum(counts)

        stage1_bits = 1 if bits_per_dim == 1 else 2
        bpv = dim // 8 if stage1_bits == 1 else dim // 4
        list_blocks = ((counts + np.uint64(15)) // np.uint64(16)).astype(np.uint64)
        list_packed_byte_offsets = np.zeros(k + 1, dtype=np.uint64)
        list_packed_byte_offsets[1:] = np.cumsum(list_blocks * np.uint64(bpv * 16))
        total_packed_bytes = int(list_packed_byte_offsets[-1])

        packed_codes = np.empty(total_packed_bytes, dtype=np.uint8)
        factors = np.empty(n, dtype=np.float32)
        proj_mu = np.empty(n, dtype=np.float32)
        lo2_codes = np.empty((n, bpv), dtype=np.uint8) if bits_per_dim == 4 else None
        f_fine = np.empty(n, dtype=np.float32) if bits_per_dim == 4 else None
        int8_vecs = np.empty((n, dim), dtype=np.int8) if store_int8 else None

        for c in range(k):
            s = int(list_offsets[c])
            e = int(list_offsets[c + 1])
            if e <= s:
                continue
            sub_vecs = unit[order[s:e]]
            cent = centroids[c]
            pb_s = int(list_packed_byte_offsets[c])
            pb_e = int(list_packed_byte_offsets[c + 1])

            if bits_per_dim == 1:
                enc = encode_rabitq_1bit(sub_vecs, centroid=cent, hadamard=h_mode, seed=rot_seed, cache_dir=cache_dir)
                packed = fastscan_pack_blocks(enc.codes, cache_dir=cache_dir)
                packed_codes[pb_s:pb_e] = packed.reshape(-1)
                factors[s:e] = enc.factors
                assert enc.proj_mu is not None
                proj_mu[s:e] = enc.proj_mu
            elif bits_per_dim == 2:
                enc = encode_rabitq_2bit(sub_vecs, centroid=cent, hadamard=h_mode, seed=rot_seed, cache_dir=cache_dir)
                packed = fastscan_pack_blocks(enc.codes, cache_dir=cache_dir)
                packed_codes[pb_s:pb_e] = packed.reshape(-1)
                factors[s:e] = enc.factors
                assert enc.proj_mu is not None
                proj_mu[s:e] = enc.proj_mu
            else:
                enc4 = encode_rabitq_4bit_split(
                    sub_vecs, centroid=cent, hadamard=h_mode, seed=rot_seed, cache_dir=cache_dir
                )
                packed_codes[pb_s:pb_e] = enc4.packed_hi2.reshape(-1)
                factors[s:e] = enc4.f_coarse
                assert enc4.proj_mu is not None
                proj_mu[s:e] = enc4.proj_mu
                assert lo2_codes is not None and f_fine is not None
                lo2_codes[s:e] = enc4.lo2_codes
                f_fine[s:e] = enc4.f_fine

            if int8_vecs is not None:
                i8_sub, _ = quantize_int8(sub_vecs, cache_dir=cache_dir)
                int8_vecs[s:e] = i8_sub

        return cls(
            centroids=centroids,
            list_offsets=list_offsets,
            list_packed_byte_offsets=list_packed_byte_offsets,
            orig_ids=order,
            packed_codes=packed_codes,
            factors=factors,
            proj_mu=proj_mu,
            lo2_codes=lo2_codes,
            f_fine=f_fine,
            int8_vecs=int8_vecs,
            dim=dim,
            bits_per_dim=bits_per_dim,
            hadamard=h_mode,
            n=n,
            rotation_seed=rot_seed,
        )

    @property
    def bytes_per_vector(self) -> float:
        total = int(self.packed_codes.nbytes + self.factors.nbytes + self.proj_mu.nbytes + self.orig_ids.nbytes)
        if self.lo2_codes is not None:
            total += int(self.lo2_codes.nbytes)
        if self.f_fine is not None:
            total += int(self.f_fine.nbytes)
        if self.int8_vecs is not None:
            total += int(self.int8_vecs.nbytes)
        return total / float(max(self.n, 1))

    def search(
        self,
        q_vec: npt.NDArray[np.float32],
        *,
        out_k: int = 10,
        nprobe: int = 12,
        cand_k: int = 128,
        cache_dir: Path | None = None,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        """Query top `nprobe` IVF lists with pre-transposed NEON FastScan and min-heap block skipping."""
        if out_k <= 0 or nprobe <= 0 or cand_k <= 0 or self.n == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        q_arr = np.asarray(q_vec, dtype=np.float32).reshape(-1)
        if q_arr.size < self.dim:
            raise ValueError(f"q_vec length {q_arr.size} < dim {self.dim}")
        q_c = np.ascontiguousarray(q_arr[: self.dim], dtype=np.float32)
        if not bool(np.all(np.isfinite(q_c))):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        lib = load_native_lib(cache_dir)
        if lib is None:
            raise RuntimeError("Native C99/NEON library is required for IVFRaBitQIndex.search")
        want_out = min(out_k, cand_k, self.n)
        out_idx = np.empty(want_out, dtype=np.int64)
        out_score = np.empty(want_out, dtype=np.float32)
        with scoped_native_seed(lib, self.rotation_seed):
            written = int(
                lib.rabitq_ivf_search_topk(
                    self.centroids.ctypes.data,
                    int(self.centroids.shape[0]),
                    self.list_offsets.ctypes.data,
                    self.list_packed_byte_offsets.ctypes.data,
                    self.orig_ids.ctypes.data,
                    self.packed_codes.ctypes.data,
                    self.factors.ctypes.data,
                    self.proj_mu.ctypes.data,
                    int(self.lo2_codes.ctypes.data) if self.lo2_codes is not None else 0,
                    int(self.f_fine.ctypes.data) if self.f_fine is not None else 0,
                    int(self.int8_vecs.ctypes.data) if self.int8_vecs is not None else 0,
                    self.dim,
                    int(self.bits_per_dim),
                    q_c.ctypes.data,
                    int(nprobe),
                    int(self.hadamard),
                    int(cand_k),
                    int(want_out),
                    out_idx.ctypes.data,
                    out_score.ctypes.data,
                )
            )
        return out_idx[:written], out_score[:written]
