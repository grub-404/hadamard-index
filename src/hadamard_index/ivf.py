from __future__ import annotations

import contextlib
import json
import math
import os
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from hadamard_index._native import (
    DEFAULT_ROTATION_SEED,
    load_native_lib,
    resolve_rotation_seed,
    scoped_native_seed,
)
from hadamard_index.fastscan import rabitq_search_packed_topk
from hadamard_index.quantize import (
    SUPPORTED_DIMS,
    _hadamard_mode,
    encode_rabitq_1bit,
    encode_rabitq_2bit,
    encode_rabitq_4bit_split,
    fastscan_pack_blocks,
    quantize_int8,
)

_FORMAT_NAME = "hadamard-index.ivf-rabitq"
_FORMAT_VERSION = 1
_META_FILE = "meta.json"
_META_MAX_BYTES = 1 << 16
_META_KEYS = frozenset(
    {
        "format",
        "format_version",
        "dim",
        "bits_per_dim",
        "hadamard",
        "n",
        "n_lists",
        "rotation_seed",
        "has_int8",
    }
)
_INT63_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_ARRAY_DTYPES: dict[str, npt.DTypeLike] = {
    "centroids.bin": np.float32,
    "list_offsets.bin": np.uint64,
    "list_packed_byte_offsets.bin": np.uint64,
    "orig_ids.bin": np.int64,
    "packed_codes.bin": np.uint8,
    "factors.bin": np.float32,
    "proj_mu.bin": np.float32,
    "lo2_codes.bin": np.uint8,
    "f_fine.bin": np.float32,
    "int8_vecs.bin": np.int8,
}


def fit_spherical_kmeans(
    vectors: npt.NDArray[np.float32],
    *,
    n_lists: int = 128,
    n_iter: int = 15,
    max_train: int = 65_536,
    seed: int = 42,
) -> npt.NDArray[np.float32]:

    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("vectors must be a non-empty 2D array of shape (N, D)")
    n, dim = int(arr.shape[0]), int(arr.shape[1])
    k = min(max(1, n_lists), n)
    rng = np.random.default_rng(seed)

    if n > max_train:
        train_idx = rng.choice(n, size=max_train, replace=False)
        train = arr[train_idx]
    else:
        train = arr
    norms = np.linalg.norm(train, axis=1, keepdims=True)
    train_u = np.where(norms > 1e-8, train / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
    m = int(train_u.shape[0])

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


def _open_regular(path: Path) -> int:
    try:
        fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW)
    except OSError as exc:
        raise ValueError(f"cannot open {path.name} without following symlinks: {exc}") from exc
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError(f"{path.name} is not a regular file")
    return fd


def _read_meta(root: Path) -> dict[str, Any]:
    with os.fdopen(_open_regular(root / _META_FILE), "rb") as f:
        raw = f.read(_META_MAX_BYTES + 1)
    if len(raw) > _META_MAX_BYTES:
        raise ValueError("meta.json is too large")
    try:
        meta = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"meta.json is not valid JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise TypeError("meta.json must contain a JSON object")
    return meta


def _meta_int(meta: dict[str, Any], key: str, lo: int, hi: int) -> int:
    value = meta[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"meta.json field {key!r} must be an integer")
    if not lo <= value <= hi:
        raise ValueError(f"meta.json field {key!r}={value} is outside [{lo}, {hi}]")
    return value


def _load_array(
    root: Path,
    name: str,
    dtype: npt.DTypeLike,
    shape: tuple[int, ...],
    *,
    mmap: bool,
) -> npt.NDArray[Any]:
    count = math.prod(shape)
    expected = count * np.dtype(dtype).itemsize
    with os.fdopen(_open_regular(root / name), "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size != expected:
            raise ValueError(f"{name} has {size} bytes, expected {expected}")
        if count == 0:
            return np.empty(shape, dtype=dtype)
        if mmap:
            return np.memmap(f, dtype=dtype, mode="r", shape=shape)
        data = f.read(expected)
    if len(data) != expected:
        raise ValueError(f"{name} changed size while loading")
    return np.frombuffer(data, dtype=dtype).reshape(shape).copy()


def _check_offsets(offs: npt.NDArray[Any], last: int, name: str) -> None:
    if int(offs[0]) != 0 or int(offs[-1]) != last:
        raise ValueError(f"{name} must start at 0 and end at {last}")
    if not bool(np.all(offs[1:] >= offs[:-1])):
        raise ValueError(f"{name} must be monotonically non-decreasing")


def _require_finite(arr: npt.NDArray[Any], name: str) -> None:
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite values")


def _atomic_write(root: Path, name: str, arr: npt.NDArray[Any]) -> None:
    target = root / name
    if target.is_symlink():
        raise ValueError(f"refusing to overwrite symlink {target}")
    payload = memoryview(np.ascontiguousarray(arr, dtype=_ARRAY_DTYPES[name])).cast("B")
    fd, tmp_name = tempfile.mkstemp(dir=root, prefix=f".{name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _atomic_write_bytes(root: Path, name: str, data: bytes) -> None:
    target = root / name
    if target.is_symlink():
        raise ValueError(f"refusing to overwrite symlink {target}")
    fd, tmp_name = tempfile.mkstemp(dir=root, prefix=f".{name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _fsync_dir(root: Path) -> None:
    if os.name != "posix":
        return
    fd = os.open(root, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass
class IVFRaBitQIndex:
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
    _closed: bool = field(default=False, init=False, repr=False, compare=False)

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

        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        unit = np.where(norms > 1e-8, arr / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
        centroids = fit_spherical_kmeans(unit, n_lists=n_lists, n_iter=n_iter, seed=seed)
        k = int(centroids.shape[0])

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

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("IVFRaBitQIndex is closed")

    def search(
        self,
        q_vec: npt.NDArray[np.float32],
        *,
        out_k: int = 10,
        nprobe: int = 12,
        cand_k: int = 128,
        cache_dir: Path | None = None,
        use_native: bool = True,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:

        self._check_open()
        if out_k <= 0 or nprobe <= 0 or cand_k <= 0 or self.n == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        q_arr = np.asarray(q_vec, dtype=np.float32).reshape(-1)
        if q_arr.size < self.dim:
            raise ValueError(f"q_vec length {q_arr.size} < dim {self.dim}")
        q_c = np.ascontiguousarray(q_arr[: self.dim], dtype=np.float32)
        if not bool(np.all(np.isfinite(q_c))):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_c))
        if not math.isfinite(q_norm) or q_norm <= 1e-8:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        q_unit = np.ascontiguousarray(q_c / np.float32(q_norm), dtype=np.float32)

        nprobe_eff = min(int(nprobe), int(self.centroids.shape[0]))
        eff_cand_k = max(int(cand_k), int(out_k))
        want_out = min(int(out_k), eff_cand_k, self.n)

        lib = load_native_lib(cache_dir) if use_native else None
        if lib is None:
            return self._search_python(q_unit, nprobe_eff, eff_cand_k, want_out)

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
                    q_unit.ctypes.data,
                    int(nprobe_eff),
                    int(self.hadamard),
                    int(eff_cand_k),
                    int(want_out),
                    out_idx.ctypes.data,
                    out_score.ctypes.data,
                )
            )
        return out_idx[:written], out_score[:written]

    def _search_python(
        self,
        q_unit: npt.NDArray[np.float32],
        nprobe: int,
        cand_k: int,
        out_k: int,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        c_norms = np.linalg.norm(self.centroids, axis=1, keepdims=True)
        c_unit = np.where(c_norms > 1e-8, self.centroids / np.maximum(c_norms, 1e-8), 0.0).astype(np.float32)
        sims = (c_unit @ q_unit).astype(np.float32)
        valid_c = (c_norms[:, 0] > 1e-8) & np.isfinite(sims)
        sims = np.where(valid_c, sims, np.float32(-1e30))
        probes = np.argsort(-sims, kind="stable")[:nprobe]
        offs = self.list_offsets.astype(np.int64)
        packed_offs = self.list_packed_byte_offsets.astype(np.int64)
        idx_parts: list[npt.NDArray[np.int64]] = []
        score_parts: list[npt.NDArray[np.float32]] = []
        for c in probes:
            list_id = int(c)
            s, e = int(offs[list_id]), int(offs[list_id + 1])
            if e <= s:
                continue
            pb_s, pb_e = int(packed_offs[list_id]), int(packed_offs[list_id + 1])
            local_idx, local_scores = rabitq_search_packed_topk(
                self.packed_codes[pb_s:pb_e],
                e - s,
                q_unit,
                cand_k,
                cand_k,
                dim=self.dim,
                bits_per_dim=self.bits_per_dim,
                factors=self.factors[s:e],
                proj_mu=self.proj_mu[s:e],
                lo2_codes=None if self.lo2_codes is None else self.lo2_codes[s:e],
                f_fine=None if self.f_fine is None else self.f_fine[s:e],
                int8_vecs=None if self.int8_vecs is None else self.int8_vecs[s:e],
                centroid=c_unit[list_id],
                hadamard=self.hadamard,
                seed=self.rotation_seed,
                use_native=False,
            )
            idx_parts.append(self.orig_ids[s + local_idx])
            score_parts.append(local_scores)
        if not idx_parts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        all_idx = np.concatenate(idx_parts)
        all_scores = np.concatenate(score_parts)
        order = np.argsort(-all_scores, kind="stable")[:out_k]
        return all_idx[order].astype(np.int64, copy=False), all_scores[order].astype(np.float32, copy=False)

    def _named_arrays(self) -> dict[str, npt.NDArray[Any]]:
        if self.bits_per_dim == 4:
            if self.lo2_codes is None or self.f_fine is None:
                raise ValueError("bits_per_dim=4 requires lo2_codes and f_fine")
        elif self.lo2_codes is not None or self.f_fine is not None:
            raise ValueError("lo2_codes and f_fine are only valid for bits_per_dim=4")
        arrays: dict[str, npt.NDArray[Any]] = {
            "centroids.bin": self.centroids,
            "list_offsets.bin": self.list_offsets,
            "list_packed_byte_offsets.bin": self.list_packed_byte_offsets,
            "orig_ids.bin": self.orig_ids,
            "packed_codes.bin": self.packed_codes,
            "factors.bin": self.factors,
            "proj_mu.bin": self.proj_mu,
        }
        if self.lo2_codes is not None:
            arrays["lo2_codes.bin"] = self.lo2_codes
        if self.f_fine is not None:
            arrays["f_fine.bin"] = self.f_fine
        if self.int8_vecs is not None:
            arrays["int8_vecs.bin"] = self.int8_vecs
        return arrays

    def save(self, directory: Path | str) -> None:

        self._check_open()
        root = Path(directory)
        if root.is_symlink():
            raise ValueError(f"refusing to save into symlink {root}")
        root.mkdir(parents=True, exist_ok=True)
        if not root.is_dir():
            raise NotADirectoryError(f"{root} is not a directory")
        arrays = self._named_arrays()
        for name, arr in arrays.items():
            _atomic_write(root, name, arr)
        meta = {
            "format": _FORMAT_NAME,
            "format_version": _FORMAT_VERSION,
            "dim": int(self.dim),
            "bits_per_dim": int(self.bits_per_dim),
            "hadamard": int(self.hadamard),
            "n": int(self.n),
            "n_lists": int(self.centroids.shape[0]),
            "rotation_seed": int(self.rotation_seed),
            "has_int8": self.int8_vecs is not None,
        }
        _atomic_write_bytes(root, _META_FILE, json.dumps(meta, sort_keys=True).encode("utf-8"))
        _fsync_dir(root)

    @classmethod
    def load(cls, directory: Path | str, *, mmap: bool = True) -> IVFRaBitQIndex:

        root = Path(directory)
        if root.is_symlink():
            raise ValueError(f"refusing to load from symlink {root}")
        if not root.is_dir():
            raise FileNotFoundError(f"index directory not found: {root}")
        meta = _read_meta(root)
        if set(meta) != _META_KEYS:
            raise ValueError("meta.json has missing or unexpected fields")
        if meta["format"] != _FORMAT_NAME:
            raise ValueError(f"meta.json format must be {_FORMAT_NAME!r}")
        _meta_int(meta, "format_version", _FORMAT_VERSION, _FORMAT_VERSION)
        dim = _meta_int(meta, "dim", 1, _INT63_MAX)
        if dim not in SUPPORTED_DIMS:
            raise ValueError(f"meta.json dim {dim} not in {SUPPORTED_DIMS}")
        bits = _meta_int(meta, "bits_per_dim", 1, 4)
        if bits not in (1, 2, 4):
            raise ValueError(f"meta.json bits_per_dim {bits} must be 1, 2, or 4")
        hadamard = _meta_int(meta, "hadamard", 0, 2)
        n = _meta_int(meta, "n", 0, _INT63_MAX)
        n_lists = _meta_int(meta, "n_lists", 1, _INT63_MAX)
        seed = _meta_int(meta, "rotation_seed", 0, _UINT64_MAX)
        has_int8 = meta["has_int8"]
        if not isinstance(has_int8, bool):
            raise TypeError("meta.json field 'has_int8' must be a boolean")
        bpv = dim // 8 if bits == 1 else dim // 4

        centroids = _load_array(root, "centroids.bin", np.float32, (n_lists, dim), mmap=mmap)
        list_offsets = _load_array(root, "list_offsets.bin", np.uint64, (n_lists + 1,), mmap=mmap)
        list_packed = _load_array(root, "list_packed_byte_offsets.bin", np.uint64, (n_lists + 1,), mmap=mmap)
        orig_ids = _load_array(root, "orig_ids.bin", np.int64, (n,), mmap=mmap)
        factors = _load_array(root, "factors.bin", np.float32, (n,), mmap=mmap)
        proj_mu = _load_array(root, "proj_mu.bin", np.float32, (n,), mmap=mmap)
        _check_offsets(list_offsets, n, "list_offsets.bin")
        packed_total = int(list_packed[-1])
        _check_offsets(list_packed, packed_total, "list_packed_byte_offsets.bin")
        counts = (list_offsets[1:] - list_offsets[:-1]).astype(np.int64)
        expected_bytes = ((counts + 15) // 16) * (bpv * 16)
        actual_bytes = (list_packed[1:] - list_packed[:-1]).astype(np.int64)
        if not bool(np.array_equal(expected_bytes, actual_bytes)):
            raise ValueError("list_packed_byte_offsets is inconsistent with list_offsets")
        packed_codes = _load_array(root, "packed_codes.bin", np.uint8, (packed_total,), mmap=mmap)
        lo2_codes: npt.NDArray[np.uint8] | None = None
        f_fine: npt.NDArray[np.float32] | None = None
        if bits == 4:
            lo2_codes = _load_array(root, "lo2_codes.bin", np.uint8, (n, bpv), mmap=mmap)
            f_fine = _load_array(root, "f_fine.bin", np.float32, (n,), mmap=mmap)
        int8_vecs: npt.NDArray[np.int8] | None = None
        if has_int8:
            int8_vecs = _load_array(root, "int8_vecs.bin", np.int8, (n, dim), mmap=mmap)

        _require_finite(centroids, "centroids")
        _require_finite(factors, "factors")
        _require_finite(proj_mu, "proj_mu")
        if f_fine is not None:
            _require_finite(f_fine, "f_fine")
        if not bool(np.all((orig_ids >= 0) & (orig_ids < n))):
            raise ValueError("orig_ids contains out-of-range entries")

        return cls(
            centroids=centroids,
            list_offsets=list_offsets,
            list_packed_byte_offsets=list_packed,
            orig_ids=orig_ids,
            packed_codes=packed_codes,
            factors=factors,
            proj_mu=proj_mu,
            lo2_codes=lo2_codes,
            f_fine=f_fine,
            int8_vecs=int8_vecs,
            dim=dim,
            bits_per_dim=bits,
            hadamard=hadamard,
            n=n,
            rotation_seed=seed,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        retired: tuple[Any, ...] = (
            self.centroids,
            self.list_offsets,
            self.list_packed_byte_offsets,
            self.orig_ids,
            self.packed_codes,
            self.factors,
            self.proj_mu,
            self.lo2_codes,
            self.f_fine,
            self.int8_vecs,
        )
        self.centroids = np.empty((0, self.dim), dtype=np.float32)
        self.list_offsets = np.empty(0, dtype=np.uint64)
        self.list_packed_byte_offsets = np.empty(0, dtype=np.uint64)
        self.orig_ids = np.empty(0, dtype=np.int64)
        self.packed_codes = np.empty(0, dtype=np.uint8)
        self.factors = np.empty(0, dtype=np.float32)
        self.proj_mu = np.empty(0, dtype=np.float32)
        self.lo2_codes = None
        self.f_fine = None
        self.int8_vecs = None
        for arr in retired:
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                with contextlib.suppress(Exception):
                    mm.close()
