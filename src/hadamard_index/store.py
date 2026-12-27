"""Zero-copy mmap Matryoshka Hadamard 1-bit/2-bit RaBitQ + int8 + external-content SQLite FTS5 store (hardened)."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sqlite3
import stat
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from hadamard_index._native import native_scan_available, resolve_rotation_seed
from hadamard_index.fastscan import rabitq_search_topk
from hadamard_index.quantize import (
    HADAMARD_ROTATION_TAG,
    HADAMARD_ROTATION_V2_TAG,
    LLOYD2_LEVELS,
    SUPPORTED_DIMS,
    encode_rabitq_1bit,
    encode_rabitq_2bit,
    hadamard_rotate,
    quantize_int8,
)

_FTS_TOK_RE = re.compile(r"[A-Za-z0-9]{2,}")
_SQL_CHUNK = 500
_MAX_QUERY_TEXT_CHARS = 4096
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink path in index store: {path}")


def _read_bytes_nofollow(path: Path) -> bytes:
    """Atomically open and read a regular file without following symlinks (prevents TOCTOU)."""
    _reject_symlink(path)
    fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular file in index store: {path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _append_bytes_nofollow(path: Path, data: bytes) -> None:
    """Atomically open (O_NOFOLLOW) and append bytes to a regular file (prevents TOCTOU)."""
    _reject_symlink(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | _O_NOFOLLOW, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular file in index store: {path}")
        with os.fdopen(fd, "ab") as fh:
            fd = -1
            fh.write(data)
    finally:
        if fd >= 0:
            os.close(fd)


def _truncate_nofollow(path: Path, size: int) -> None:
    """Atomically truncate an existing regular file without following symlinks."""
    if path.is_symlink() or not path.exists():
        return
    fd = os.open(path, os.O_WRONLY | _O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode):
            os.ftruncate(fd, size)
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    _reject_symlink(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


class HadamardStore:
    """Compact multi-dim (128..1024-d) RaBitQ + int8 + FTS5 hybrid vector store with atomic append & <1 ms reload."""

    def __init__(
        self,
        root: Path | str,
        *,
        dim: int = 256,
        bits_per_dim: int = 1,
        hadamard: bool = True,
        rotation_rounds: int = 2,
        seed: int | None = None,
        rabitq: bool = True,
        store_int8: bool = True,
        centroid: npt.NDArray[np.float32] | None = None,
    ) -> None:
        if dim not in SUPPORTED_DIMS:
            raise ValueError(f"Unsupported dim {dim}; expected one of {SUPPORTED_DIMS}")
        if bits_per_dim not in (1, 2):
            raise ValueError(f"bits_per_dim must be 1 or 2, got {bits_per_dim}")
        resolved_seed = resolve_rotation_seed(seed)

        raw_root = Path(root).expanduser()
        _reject_symlink(raw_root)
        self.root = raw_root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "meta.json"
        self.codes_path = self.root / "codes.bin"
        self.years_path = self.root / "years.bin"
        self.factors_path = self.root / "factors.bin"
        self.proj_mu_path = self.root / "proj_mu.bin"
        self.centroid_path = self.root / "centroid.bin"
        self.db_path = self.root / "docs.sqlite"
        self._lock = threading.Lock()

        for p in (
            self.meta_path,
            self.codes_path,
            self.years_path,
            self.factors_path,
            self.proj_mu_path,
            self.centroid_path,
            self.db_path,
            self.root / "docs.sqlite-wal",
            self.root / "docs.sqlite-shm",
            self.root / "docs.sqlite-journal",
        ):
            _reject_symlink(p)

        self.dim = dim
        self.bits_per_dim = bits_per_dim
        self.hadamard = hadamard
        self.rotation_rounds = (max(1, min(2, int(rotation_rounds)))) if hadamard else 0
        self.rotation_seed = resolved_seed
        self.rabitq = rabitq
        self.store_int8 = store_int8
        self.centroid: npt.NDArray[np.float32] | None = None

        if self.meta_path.is_file():
            raw_meta = json.loads(_read_bytes_nofollow(self.meta_path).decode("utf-8"))
            if not isinstance(raw_meta, dict):
                raise ValueError("Invalid meta.json: expected JSON object")
            loaded_dim = int(raw_meta.get("dim", dim))
            loaded_bits = int(raw_meta.get("bits_per_dim", 1))
            if loaded_dim not in SUPPORTED_DIMS:
                raise ValueError(f"Invalid meta.json dim {loaded_dim}; expected one of {SUPPORTED_DIMS}")
            if loaded_bits not in (1, 2):
                raise ValueError(f"Invalid meta.json bits_per_dim {loaded_bits}; expected 1 or 2")
            self.dim = loaded_dim
            self.bits_per_dim = loaded_bits
            rot_tag = str(raw_meta.get("bits_rotation", "none"))
            if rot_tag == HADAMARD_ROTATION_V2_TAG:
                self.hadamard = True
                self.rotation_rounds = 2
            elif rot_tag == HADAMARD_ROTATION_TAG:
                self.hadamard = True
                self.rotation_rounds = 1
            elif rot_tag == "none":
                self.hadamard = False
                self.rotation_rounds = 0
            else:
                raise ValueError(f"Invalid meta.json bits_rotation: {rot_tag!r}")
            self.rabitq = bool(raw_meta.get("rabitq", self.factors_path.is_file()))
            self.store_int8 = bool(raw_meta.get("store_int8", True))
            if "rotation_seed" in raw_meta and raw_meta["rotation_seed"] is not None:
                self.rotation_seed = resolve_rotation_seed(int(raw_meta["rotation_seed"]))

        self._bytes_per_code = self.dim // 8 if self.bits_per_dim == 1 else self.dim // 4
        if self.dim == 256 and self.bits_per_dim == 1:
            self.bits_path = self.root / "bits_256.bin"
        else:
            self.bits_path = self.root / f"codes_{self.dim}_{self.bits_per_dim}b.bin"
        self.int8_path = self.root / f"int8_{self.dim}.bin"
        _reject_symlink(self.bits_path)
        _reject_symlink(self.int8_path)

        if centroid is not None:
            c_arr = np.ascontiguousarray(centroid, dtype=np.float32).reshape(self.dim)
            if not bool(np.all(np.isfinite(c_arr))):
                raise ValueError("centroid must contain only finite float32 values")
            self.centroid = c_arr
            _atomic_write_bytes(self.centroid_path, c_arr.tobytes())
        elif self.centroid_path.is_file() and self.centroid_path.stat().st_size == self.dim * 4:
            loaded_c = np.frombuffer(_read_bytes_nofollow(self.centroid_path), dtype=np.float32).copy()
            if not bool(np.all(np.isfinite(loaded_c))):
                raise ValueError("Corrupted centroid.bin: non-finite float32 values")
            self.centroid = loaded_c

        self.n = 0
        self.bits: npt.NDArray[np.uint8] = np.empty((0, self._bytes_per_code), dtype=np.uint8)
        self.factors: npt.NDArray[np.float32] | None = np.empty(0, dtype=np.float32) if self.rabitq else None
        self.proj_mu: npt.NDArray[np.float32] | None = (
            np.empty(0, dtype=np.float32) if (self.rabitq and self.centroid is not None) else None
        )
        self.int8: npt.NDArray[np.int8] | None = np.empty((0, self.dim), dtype=np.int8) if self.store_int8 else None
        self.codes: npt.NDArray[np.uint8] = np.empty(0, dtype=np.uint8)
        self.years: npt.NDArray[np.int16] = np.empty(0, dtype=np.int16)
        self._scratch: npt.NDArray[np.uint16] = np.empty(0, dtype=np.uint16)

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute("PRAGMA trusted_schema = OFF")
        self.conn.execute("PRAGMA cell_size_check = ON")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS docs (
                idx INTEGER PRIMARY KEY,
                doc_id TEXT UNIQUE NOT NULL,
                code INTEGER NOT NULL DEFAULT 0,
                year INTEGER NOT NULL DEFAULT 0,
                title TEXT NOT NULL DEFAULT '',
                body TEXT NOT NULL DEFAULT '',
                meta_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                title, body, content='docs', content_rowid='idx'
            )
            """
        )
        self.conn.commit()
        if not self.meta_path.is_file():
            self._write_meta(0)
        self.reload_tail()

    def _rotation_tag(self) -> str:
        if not self.hadamard or self.rotation_rounds <= 0:
            return "none"
        return HADAMARD_ROTATION_V2_TAG if self.rotation_rounds >= 2 else HADAMARD_ROTATION_TAG

    def _nominal_bytes_per_vector(self) -> int:
        total = self._bytes_per_code
        if self.rabitq:
            total += 4
            if self.centroid is not None:
                total += 4
        if self.store_int8:
            total += self.dim
        return total

    def _write_meta(self, n_docs: int) -> None:
        payload = {
            "n_docs": int(n_docs),
            "dim": int(self.dim),
            "bits_per_dim": int(self.bits_per_dim),
            "bits_rotation": self._rotation_tag(),
            "rotation_seed": int(self.rotation_seed),
            "rabitq": bool(self.rabitq),
            "store_int8": bool(self.store_int8),
            "has_centroid": self.centroid is not None,
            "bytes_per_vector": self._nominal_bytes_per_vector(),
        }
        _atomic_write_bytes(self.meta_path, json.dumps(payload, indent=2).encode("utf-8"))

    def _close_mmaps(self) -> None:
        for arr in (self.bits, self.factors, self.proj_mu, self.int8, self.codes, self.years):
            if arr is None:
                continue
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                with contextlib.suppress(Exception):
                    mm.close()

    def close(self) -> None:
        with self._lock:
            self._close_mmaps()
            with contextlib.suppress(Exception):
                self.conn.close()

    def reload_tail(self) -> int:
        with self._lock:
            self._close_mmaps()
            for p in (
                self.bits_path,
                self.int8_path,
                self.factors_path,
                self.proj_mu_path,
                self.codes_path,
                self.years_path,
            ):
                _reject_symlink(p)
            n_bits = (self.bits_path.stat().st_size // self._bytes_per_code) if self.bits_path.is_file() else 0
            n = n_bits
            if self.store_int8:
                n_i8 = (self.int8_path.stat().st_size // self.dim) if self.int8_path.is_file() else 0
                n = min(n, n_i8)
            if self.rabitq:
                n_fac = (self.factors_path.stat().st_size // 4) if self.factors_path.is_file() else 0
                n = min(n, n_fac)
                if self.centroid is not None:
                    n_pm = (self.proj_mu_path.stat().st_size // 4) if self.proj_mu_path.is_file() else 0
                    n = min(n, n_pm)
            self.n = n
            if n == 0:
                self.bits = np.empty((0, self._bytes_per_code), dtype=np.uint8)
                self.factors = np.empty(0, dtype=np.float32) if self.rabitq else None
                self.proj_mu = np.empty(0, dtype=np.float32) if (self.rabitq and self.centroid is not None) else None
                self.int8 = np.empty((0, self.dim), dtype=np.int8) if self.store_int8 else None
                self.codes = np.empty(0, dtype=np.uint8)
                self.years = np.empty(0, dtype=np.int16)
                self._scratch = np.empty(0, dtype=np.uint16)
                return 0
            self.bits = np.memmap(self.bits_path, dtype=np.uint8, mode="r", shape=(n, self._bytes_per_code))
            self.factors = np.memmap(self.factors_path, dtype=np.float32, mode="r", shape=(n,)) if self.rabitq else None
            self.proj_mu = (
                np.memmap(self.proj_mu_path, dtype=np.float32, mode="r", shape=(n,))
                if (self.rabitq and self.centroid is not None)
                else None
            )
            self.int8 = (
                np.memmap(self.int8_path, dtype=np.int8, mode="r", shape=(n, self.dim)) if self.store_int8 else None
            )
            self.codes = (
                np.memmap(self.codes_path, dtype=np.uint8, mode="r", shape=(n,))
                if self.codes_path.is_file() and self.codes_path.stat().st_size >= n
                else np.zeros(n, dtype=np.uint8)
            )
            self.years = (
                np.memmap(self.years_path, dtype=np.int16, mode="r", shape=(n,))
                if self.years_path.is_file() and self.years_path.stat().st_size >= n * 2
                else np.zeros(n, dtype=np.int16)
            )
            if self._scratch.size < n:
                self._scratch = np.empty(n, dtype=np.uint16)
            return n

    def add(
        self,
        doc_ids: Sequence[str],
        vectors: npt.NDArray[np.float32],
        *,
        titles: Sequence[str] | None = None,
        bodies: Sequence[str] | None = None,
        metadata: Sequence[dict[str, Any]] | None = None,
        codes: Sequence[int] | None = None,
        years: Sequence[int] | None = None,
    ) -> int:
        m = len(doc_ids)
        if m == 0:
            return 0
        if getattr(vectors, "dtype", None) == object:
            raise TypeError("vectors must be a numeric array, not dtype=object")
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.size != m * self.dim:
            raise ValueError(f"vectors size {vecs.size} != len(doc_ids) * dim ({m * self.dim})")
        vecs = vecs.reshape(m, self.dim)
        if not bool(np.all(np.isfinite(vecs))):
            raise ValueError("vectors must contain only finite float32 values")

        for opt_name, opt_seq in (
            ("titles", titles),
            ("bodies", bodies),
            ("metadata", metadata),
            ("codes", codes),
            ("years", years),
        ):
            if opt_seq is not None and len(opt_seq) != m:
                raise ValueError(f"{opt_name} length {len(opt_seq)} != doc_ids length {m}")

        if codes is not None:
            for c_val in codes:
                ci = int(c_val)
                if not (0 <= ci <= 255):
                    raise ValueError(f"code value {ci} out of uint8 range [0, 255]")
        if years is not None:
            for y_val in years:
                yi = int(y_val)
                if not (-32768 <= yi <= 32767):
                    raise ValueError(f"year value {yi} out of int16 range [-32768, 32767]")

        with self._lock:
            existing: set[str] = set()
            str_ids = [str(d) for d in doc_ids]
            for s in range(0, m, _SQL_CHUNK):
                chunk_ids = str_ids[s : s + _SQL_CHUNK]
                ph = ",".join("?" for _ in chunk_ids)
                for row in self.conn.execute(f"SELECT doc_id FROM docs WHERE doc_id IN ({ph})", chunk_ids).fetchall():
                    existing.add(str(row[0]))

            seen_batch: set[str] = set()
            keep_idx: list[int] = []
            for i, did in enumerate(str_ids):
                if did not in existing and did not in seen_batch:
                    seen_batch.add(did)
                    keep_idx.append(i)
            if not keep_idx:
                return 0

            keep_vecs = vecs[keep_idx]
            if self.bits_per_dim == 1:
                enc = encode_rabitq_1bit(
                    keep_vecs,
                    centroid=self.centroid,
                    hadamard=self.rotation_rounds,
                    seed=self.rotation_seed,
                )
            else:
                enc = encode_rabitq_2bit(
                    keep_vecs,
                    centroid=self.centroid,
                    hadamard=self.rotation_rounds,
                    seed=self.rotation_seed,
                )
            new_i8: npt.NDArray[np.int8] | None = None
            if self.store_int8:
                new_i8, _ = quantize_int8(keep_vecs)
            new_codes = np.asarray([int(codes[i]) if codes is not None else 0 for i in keep_idx], dtype=np.uint8)
            new_years = np.asarray([int(years[i]) if years is not None else 0 for i in keep_idx], dtype=np.int16)

            for p in (
                self.bits_path,
                self.factors_path,
                self.proj_mu_path,
                self.int8_path,
                self.codes_path,
                self.years_path,
            ):
                _reject_symlink(p)

            orig_bits = self.bits_path.stat().st_size if self.bits_path.is_file() else 0
            orig_fac = self.factors_path.stat().st_size if self.factors_path.is_file() else 0
            orig_pm = self.proj_mu_path.stat().st_size if self.proj_mu_path.is_file() else 0
            orig_i8 = self.int8_path.stat().st_size if self.int8_path.is_file() else 0
            orig_codes = self.codes_path.stat().st_size if self.codes_path.is_file() else 0
            orig_years = self.years_path.stat().st_size if self.years_path.is_file() else 0
            base_idx = self.n

            rows = [
                (
                    base_idx + j,
                    str_ids[i],
                    int(new_codes[j]),
                    int(new_years[j]),
                    str(titles[i]) if titles is not None else "",
                    str(bodies[i]) if bodies is not None else "",
                    json.dumps(metadata[i], ensure_ascii=False) if metadata is not None else "{}",
                )
                for j, i in enumerate(keep_idx)
            ]
            try:
                _append_bytes_nofollow(self.bits_path, enc.codes.tobytes())
                if self.rabitq:
                    _append_bytes_nofollow(self.factors_path, enc.factors.tobytes())
                    if enc.proj_mu is not None:
                        _append_bytes_nofollow(self.proj_mu_path, enc.proj_mu.tobytes())
                if self.store_int8 and new_i8 is not None:
                    _append_bytes_nofollow(self.int8_path, new_i8.tobytes())
                _append_bytes_nofollow(self.codes_path, new_codes.tobytes())
                _append_bytes_nofollow(self.years_path, new_years.tobytes())
                self.conn.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?,?)", rows)
                self.conn.executemany(
                    "INSERT INTO docs_fts(rowid, title, body) VALUES (?,?,?)",
                    [(r[0], r[4], r[5]) for r in rows],
                )
                self.conn.commit()
                self._write_meta(base_idx + len(rows))
            except Exception:
                with contextlib.suppress(Exception):
                    self.conn.rollback()
                for p, sz in (
                    (self.bits_path, orig_bits),
                    (self.factors_path, orig_fac),
                    (self.proj_mu_path, orig_pm),
                    (self.int8_path, orig_i8),
                    (self.codes_path, orig_codes),
                    (self.years_path, orig_years),
                ):
                    with contextlib.suppress(OSError, ValueError):
                        _truncate_nofollow(p, sz)
                raise
        self.reload_tail()
        return len(rows)

    def _matches_filters(self, idx: int, filter_code: int, min_year: int, max_year: int) -> bool:
        if filter_code != -1:
            if filter_code < -3 or filter_code >= 256:
                return False
            c = int(self.codes[idx])
            if filter_code == -2 and c not in (0, 6):
                return False
            if filter_code == -3 and c >= 7:
                return False
            if filter_code >= 0 and c != filter_code:
                return False
        if min_year > 0 or max_year > 0:
            y = int(self.years[idx])
            if y <= 0:
                return False
            if min_year > 0 and y < min_year:
                return False
            if max_year > 0 and y > max_year:
                return False
        return True

    def _score_single_vector(
        self,
        idx: int,
        q_unit: npt.NDArray[np.float32],
        q_rot: npt.NDArray[np.float32],
        b_q: float,
    ) -> float:
        if self.int8 is not None:
            v = self.int8[idx].astype(np.float32)
            return float(np.dot(v, q_unit) / max(float(np.linalg.norm(v)), 1e-8))
        row = self.bits[idx]
        if self.bits_per_dim == 1:
            unpacked = np.unpackbits(row, bitorder="little")[: self.dim]
            dot = float(np.dot(np.where(unpacked > 0, 1.0, -1.0).astype(np.float32), q_rot))
        else:
            q_idx = np.empty(self.dim, dtype=np.uint8)
            q_idx[0::4] = row & np.uint8(3)
            q_idx[1::4] = (row >> np.uint8(2)) & np.uint8(3)
            q_idx[2::4] = (row >> np.uint8(4)) & np.uint8(3)
            q_idx[3::4] = (row >> np.uint8(6)) & np.uint8(3)
            dot = float(np.dot(LLOYD2_LEVELS[q_idx], q_rot))
        base = float(self.proj_mu[idx]) * b_q if self.proj_mu is not None else 0.0
        if self.factors is not None:
            est = base + float(self.factors[idx]) * dot
            return est if math.isfinite(est) else -1e30
        default_scale = (
            1.25331414 / math.sqrt(float(self.dim))
            if self.bits_per_dim == 1
            else 1.0 / (0.88253 * math.sqrt(float(self.dim)))
        )
        est = base + default_scale * dot
        return est if math.isfinite(est) else -1e30

    def search(
        self,
        q_vec: npt.NDArray[np.float32],
        *,
        top_k: int = 10,
        query_text: str = "",
        fts_weight: float = 0.03,
        fusion: Literal["convex", "rrf"] = "convex",
        rrf_k: int = 60,
        rrf_fts_weight: float = 1.0,
        filter_code: int = -1,
        min_year: int = 0,
        max_year: int = 0,
        cand_k: int = 256,
    ) -> list[dict[str, Any]]:
        if getattr(q_vec, "dtype", None) == object:
            raise TypeError("q_vec must be a numeric array, not dtype=object")
        q_arr = np.asarray(q_vec, dtype=np.float32).reshape(-1)
        if q_arr.size < self.dim:
            raise ValueError(f"q_vec length {q_arr.size} < dim {self.dim}")
        q_slice = np.ascontiguousarray(q_arr[: self.dim], dtype=np.float32)
        if not bool(np.all(np.isfinite(q_slice))):
            raise ValueError("q_vec must contain only finite float32 values")

        with self._lock:
            if self.n == 0 or top_k <= 0:
                return []
            idxs, coss = rabitq_search_topk(
                self.bits,
                q_slice,
                max(cand_k, top_k * 8),
                max(top_k * 2, 32),
                dim=self.dim,
                bits_per_dim=self.bits_per_dim,
                factors=self.factors,
                proj_mu=self.proj_mu,
                int8_vecs=self.int8,
                centroid=self.centroid,
                filter_codes=self.codes if filter_code != -1 else None,
                filter_mode=filter_code,
                years=self.years if (min_year > 0 or max_year > 0) else None,
                min_year=min_year,
                max_year=max_year,
                hadamard=self.rotation_rounds,
                seed=self.rotation_seed,
                scratch=self._scratch,
            )
            scores: dict[int, float] = {int(i): float(c) for i, c in zip(idxs, coss, strict=True)}
            vec_rank: dict[int, int] = {int(i): rank + 1 for rank, i in enumerate(idxs)}
            fts_rank: dict[int, int] = {}
            fts_boost: dict[int, float] = {}

            bounded_text = query_text[:_MAX_QUERY_TEXT_CHARS]
            if bounded_text.strip() and (fusion == "rrf" or fts_weight > 0.0):
                toks = list(dict.fromkeys(_FTS_TOK_RE.findall(bounded_text.lower())))[:8]
                if toks:
                    fts_q = " OR ".join(f'"{t}"' for t in toks)
                    with contextlib.suppress(sqlite3.OperationalError):
                        frows = self.conn.execute(
                            "SELECT rowid, bm25(docs_fts) FROM docs_fts WHERE docs_fts MATCH ? "
                            "ORDER BY bm25(docs_fts) LIMIT 64",
                            (fts_q,),
                        ).fetchall()
                        q_unit = (q_slice / np.float32(max(float(np.linalg.norm(q_slice)), 1e-8))).astype(np.float32)
                        q_for_rot = q_unit
                        b_q = 0.0
                        if self.centroid is not None and self.proj_mu is not None:
                            mu_nrm = float(np.linalg.norm(self.centroid))
                            if mu_nrm > 1e-8:
                                mu_hat = (self.centroid / np.float32(mu_nrm)).astype(np.float32)
                                b_q = float(np.dot(q_unit, mu_hat))
                                q_for_rot = (q_unit - np.float32(b_q) * mu_hat).astype(np.float32)
                        q_rot = (
                            hadamard_rotate(q_for_rot, rounds=self.rotation_rounds, seed=self.rotation_seed)
                            if self.rotation_rounds > 0
                            else q_for_rot
                        )
                        filtered_rank = 0
                        for rid, _bm25 in frows:
                            ri = int(rid)
                            if not (0 <= ri < self.n):
                                continue
                            if not self._matches_filters(ri, filter_code, min_year, max_year):
                                continue
                            filtered_rank += 1
                            fts_rank[ri] = filtered_rank
                            fts_boost[ri] = fts_weight / (1.0 + (filtered_rank - 1) * 0.5)
                            if ri not in scores:
                                scores[ri] = self._score_single_vector(ri, q_unit, q_rot, b_q)
                            if filtered_rank >= 24:
                                break
            if not scores:
                return []
            score_keys = list(scores)
            rows: list[Any] = []
            for s in range(0, len(score_keys), _SQL_CHUNK):
                chunk_keys = score_keys[s : s + _SQL_CHUNK]
                ph = ",".join("?" for _ in chunk_keys)
                rows.extend(
                    self.conn.execute(
                        f"SELECT idx, doc_id, code, year, title, body, meta_json FROM docs WHERE idx IN ({ph})",
                        chunk_keys,
                    ).fetchall()
                )

        out: list[dict[str, Any]] = []
        k_rrf = max(int(rrf_k), 1)
        for idx, did, code, year, title, body, meta_json in rows:
            i = int(idx)
            vec_cos = scores[i]
            if fusion == "rrf":
                s_vec = 1.0 / (k_rrf + vec_rank[i]) if i in vec_rank else 0.0
                s_fts = rrf_fts_weight / (k_rrf + fts_rank[i]) if i in fts_rank else 0.0
                final_score = s_vec + s_fts
            else:
                final_score = vec_cos + fts_boost.get(i, 0.0)
            try:
                parsed_meta = json.loads(str(meta_json))
                if not isinstance(parsed_meta, dict):
                    parsed_meta = {}
            except (ValueError, TypeError):
                parsed_meta = {}
            out.append(
                {
                    "doc_id": str(did),
                    "code": int(code),
                    "year": int(year),
                    "title": str(title),
                    "body": str(body),
                    "metadata": parsed_meta,
                    "vec_cos": round(vec_cos, 4),
                    "score": round(final_score, 6 if fusion == "rrf" else 4),
                }
            )
        out.sort(key=lambda r: float(r["score"]), reverse=True)
        return out[:top_k]

    def stats(self) -> dict[str, Any]:
        paths = (
            self.bits_path,
            self.factors_path,
            self.proj_mu_path,
            self.int8_path,
            self.codes_path,
            self.years_path,
        )
        vec_bytes = sum(p.stat().st_size for p in paths if p.is_file() and not p.is_symlink())
        db_bytes = self.db_path.stat().st_size if (self.db_path.is_file() and not self.db_path.is_symlink()) else 0
        return {
            "n_vectors": self.n,
            "dim": self.dim,
            "bits_per_dim": self.bits_per_dim,
            "hadamard": self.hadamard,
            "bits_rotation": self._rotation_tag(),
            "rotation_seed": int(self.rotation_seed),
            "rabitq": self.rabitq,
            "store_int8": self.store_int8,
            "has_centroid": self.centroid is not None,
            "native_neon": native_scan_available(),
            "vector_bytes": vec_bytes,
            "sqlite_bytes": db_bytes,
            "bytes_per_vector": round(vec_bytes / self.n, 1) if self.n else 0.0,
        }
