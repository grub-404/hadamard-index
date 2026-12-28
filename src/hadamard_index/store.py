from __future__ import annotations

import contextlib
import json
import math
import operator
import os
import re
import sqlite3
import stat
import tempfile
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from hadamard_index._native import native_scan_available, resolve_rotation_seed
from hadamard_index.fastscan import rabitq_search_packed_topk, rabitq_search_topk
from hadamard_index.quantize import (
    HADAMARD_ROTATION_TAG,
    HADAMARD_ROTATION_V2_TAG,
    LLOYD2_LEVELS,
    LLOYD4_LEVELS,
    SUPPORTED_DIMS,
    encode_rabitq_1bit,
    encode_rabitq_2bit,
    encode_rabitq_4bit_split,
    fastscan_pack_blocks,
    hadamard_rotate,
    quantize_int8,
)

_FTS_TOK_RE = re.compile(r"[^\W_]{2,}", re.UNICODE)
_SQL_CHUNK = 500
_MAX_QUERY_TEXT_CHARS = 4096
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_LOCK_NAME = ".store.lock"
_UNSET = object()
_DEFAULTS: dict[str, Any] = {
    "dim": 256,
    "bits_per_dim": 1,
    "hadamard": True,
    "rotation_rounds": 2,
    "seed": None,
    "rabitq": True,
    "store_int8": True,
    "centroid": None,
    "packed_fastscan": True,
}


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink path in index store: {path}")


def _read_bytes_nofollow(path: Path) -> bytes:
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
    _reject_symlink(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | _O_NOFOLLOW, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular file in index store: {path}")
        with os.fdopen(fd, "ab") as fh:
            fd = -1
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    finally:
        if fd >= 0:
            os.close(fd)


def _truncate_nofollow(path: Path, size: int) -> None:
    if path.is_symlink() or not path.exists():
        return
    fd = os.open(path, os.O_WRONLY | _O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode) and st.st_size > size:
            os.ftruncate(fd, size)
            os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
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
        if os.name == "posix":
            _fsync_dir(path.parent)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _file_size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def _rows_on_disk(path: Path, stride: int) -> int:
    if not path.is_file():
        return 0
    return path.stat().st_size // stride


def _checked_int(value: Any, lo: int, hi: int, label: str, dtype_name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{label} value must be an integer, not bool")
    iv = operator.index(value)
    if not lo <= iv <= hi:
        raise ValueError(f"{label} value {iv} out of {dtype_name} range [{lo}, {hi}]")
    return iv


def _unpack_2bit(row: npt.NDArray[np.uint8], dim: int) -> npt.NDArray[np.uint8]:
    q_idx = np.empty(dim, dtype=np.uint8)
    q_idx[0::4] = row & np.uint8(3)
    q_idx[1::4] = (row >> np.uint8(2)) & np.uint8(3)
    q_idx[2::4] = (row >> np.uint8(4)) & np.uint8(3)
    q_idx[3::4] = (row >> np.uint8(6)) & np.uint8(3)
    return q_idx


def _close_mmap_arrays(arrays: Sequence[Any]) -> None:
    for arr in arrays:
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            with contextlib.suppress(Exception):
                mm.close()


class HadamardStore:
    def __init__(
        self,
        root: Path | str,
        *,
        dim: int | object = _UNSET,
        bits_per_dim: int | object = _UNSET,
        hadamard: bool | object = _UNSET,
        rotation_rounds: int | object = _UNSET,
        seed: int | None | object = _UNSET,
        rabitq: bool | object = _UNSET,
        store_int8: bool | object = _UNSET,
        centroid: npt.NDArray[np.float32] | None | object = _UNSET,
        packed_fastscan: bool | object = _UNSET,
    ) -> None:
        passed: dict[str, Any] = {
            key: value
            for key, value in (
                ("dim", dim),
                ("bits_per_dim", bits_per_dim),
                ("hadamard", hadamard),
                ("rotation_rounds", rotation_rounds),
                ("seed", seed),
                ("rabitq", rabitq),
                ("store_int8", store_int8),
                ("centroid", centroid),
                ("packed_fastscan", packed_fastscan),
            )
            if value is not _UNSET
        }

        raw_root = Path(root).expanduser()
        _reject_symlink(raw_root)
        self.root = raw_root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._closed = False
        self._lock = threading.Lock()
        self._meta_n_docs: int | None = None
        self._packed_fastscan = bool(passed.get("packed_fastscan", True))

        self.meta_path = self.root / "meta.json"
        self.codes_path = self.root / "codes.bin"
        self.years_path = self.root / "years.bin"
        self.type_bits_path = self.root / "type_bits.bin"
        self.dates_path = self.root / "dates.bin"
        self.factors_path = self.root / "factors.bin"
        self.proj_mu_path = self.root / "proj_mu.bin"
        self.centroid_path = self.root / "centroid.bin"
        self.deleted_path = self.root / "deleted.bin"
        self.f_fine_path = self.root / "f_fine.bin"
        self.lock_path = self.root / _LOCK_NAME
        self.db_path = self.root / "docs.sqlite"

        raw_meta = self._read_meta()
        cfg = self._resolve_config(passed, raw_meta)
        self.dim = int(cfg["dim"])
        self.bits_per_dim = int(cfg["bits_per_dim"])
        self.hadamard = bool(cfg["hadamard"])
        self.rotation_rounds = int(cfg["rotation_rounds"])
        self.rotation_seed = int(cfg["rotation_seed"])
        self.rabitq = bool(cfg["rabitq"])
        self.store_int8 = bool(cfg["store_int8"])

        self._bytes_per_code = self.dim // 8 if self.bits_per_dim == 1 else self.dim // 4
        if self.dim == 256 and self.bits_per_dim == 1:
            self.bits_path = self.root / "bits_256.bin"
        else:
            self.bits_path = self.root / f"codes_{self.dim}_{self.bits_per_dim}b.bin"
        self.int8_path = self.root / f"int8_{self.dim}.bin"
        self.lo2_path = self.root / f"lo2_{self.dim}.bin"

        guarded = (
            self.meta_path,
            self.codes_path,
            self.years_path,
            self.type_bits_path,
            self.dates_path,
            self.factors_path,
            self.proj_mu_path,
            self.centroid_path,
            self.deleted_path,
            self.f_fine_path,
            self.lo2_path,
            self.bits_path,
            self.int8_path,
            self.lock_path,
            self.db_path,
            self.root / "docs.sqlite-wal",
            self.root / "docs.sqlite-shm",
            self.root / "docs.sqlite-journal",
        )
        for p in guarded:
            _reject_symlink(p)

        self.centroid: npt.NDArray[np.float32] | None = None
        self.n = 0
        self._n_deleted = 0
        self.bits: npt.NDArray[np.uint8] = np.empty((0, self._bytes_per_code), dtype=np.uint8)
        self.factors: npt.NDArray[np.float32] | None = None
        self.proj_mu: npt.NDArray[np.float32] | None = None
        self.int8: npt.NDArray[np.int8] | None = None
        self.lo2_codes: npt.NDArray[np.uint8] | None = None
        self.f_fine: npt.NDArray[np.float32] | None = None
        self.codes: npt.NDArray[np.uint8] = np.empty(0, dtype=np.uint8)
        self.years: npt.NDArray[np.int16] = np.empty(0, dtype=np.int16)
        self.type_bits: npt.NDArray[np.uint32] | None = None
        self.dates: npt.NDArray[np.int32] | None = None
        self.deleted: npt.NDArray[np.uint8] = np.empty(0, dtype=np.uint8)
        self._packed_codes: npt.NDArray[np.uint8] | None = None
        self._scratch: npt.NDArray[np.uint16] = np.empty(0, dtype=np.uint16)

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        try:
            self._init_schema()
            self.centroid = self._resolve_centroid(passed, raw_meta)
            with self._dir_lock(), self._lock:
                self._recover_and_sync()
                self._reload_unlocked()
            self._validate_loaded_arrays()
        except BaseException:
            self.close()
            raise

    def _read_meta(self) -> dict[str, Any] | None:
        _reject_symlink(self.meta_path)
        if not self.meta_path.is_file():
            return None
        raw = json.loads(_read_bytes_nofollow(self.meta_path).decode("utf-8"))
        if type(raw) is not dict:
            raise ValueError("Invalid meta.json: expected JSON object")
        n_docs = raw.get("n_docs")
        self._meta_n_docs = int(n_docs) if isinstance(n_docs, int) and not isinstance(n_docs, bool) else None
        return raw

    def _resolve_config(self, passed: dict[str, Any], raw: dict[str, Any] | None) -> dict[str, Any]:
        has_stored_seed = False
        if raw is None:
            cfg = {**_DEFAULTS, **passed}
            dim = int(cfg["dim"])
            bits = int(cfg["bits_per_dim"])
            hadamard = bool(cfg["hadamard"])
            rounds = max(1, min(2, int(cfg["rotation_rounds"]))) if hadamard else 0
            rabitq = bool(cfg["rabitq"])
            store_int8 = bool(cfg["store_int8"])
            seed = resolve_rotation_seed(cfg["seed"])
        else:
            dim = int(raw.get("dim", passed.get("dim", _DEFAULTS["dim"])))
            bits = int(raw.get("bits_per_dim", passed.get("bits_per_dim", _DEFAULTS["bits_per_dim"])))
            rot_tag = str(raw.get("bits_rotation", "none"))
            if rot_tag == HADAMARD_ROTATION_V2_TAG:
                hadamard, rounds = True, 2
            elif rot_tag == HADAMARD_ROTATION_TAG:
                hadamard, rounds = True, 1
            elif rot_tag == "none":
                hadamard, rounds = False, 0
            else:
                raise ValueError(f"Invalid meta.json bits_rotation: {rot_tag!r}")
            rabitq = bool(raw.get("rabitq", self.factors_path.is_file()))
            store_int8 = bool(raw.get("store_int8", True))
            if raw.get("rotation_seed") is not None:
                has_stored_seed = True
                seed = resolve_rotation_seed(int(raw["rotation_seed"]))
            else:
                seed = resolve_rotation_seed(passed.get("seed"))
            checks: dict[str, Any] = {
                "dim": dim,
                "bits_per_dim": bits,
                "hadamard": hadamard,
                "rabitq": rabitq,
                "store_int8": store_int8,
            }
            for key, stored_value in checks.items():
                if key in passed and passed[key] != stored_value:
                    raise ValueError(
                        f"{key}={passed[key]!r} conflicts with stored value {stored_value!r} in {self.root}"
                    )
            if "rotation_rounds" in passed:
                want_rounds = max(1, min(2, int(passed["rotation_rounds"]))) if hadamard else 0
                if want_rounds != rounds:
                    raise ValueError(f"rotation_rounds={want_rounds} conflicts with stored value {rounds}")
            if "seed" in passed and has_stored_seed and resolve_rotation_seed(passed["seed"]) != seed:
                raise ValueError("seed conflicts with stored rotation_seed in meta.json")

        if dim not in SUPPORTED_DIMS:
            raise ValueError(f"Unsupported dim {dim}; expected one of {SUPPORTED_DIMS}")
        if bits not in (1, 2, 4):
            raise ValueError(f"bits_per_dim must be 1, 2, or 4, got {bits}")
        if bits == 4 and not rabitq:
            raise ValueError("bits_per_dim=4 requires rabitq=True")
        if bits == 4 and not self._packed_fastscan:
            raise ValueError("bits_per_dim=4 requires packed_fastscan=True")
        return {
            "dim": dim,
            "bits_per_dim": bits,
            "hadamard": hadamard,
            "rotation_rounds": rounds,
            "rotation_seed": seed,
            "rabitq": rabitq,
            "store_int8": store_int8,
        }

    def _coerce_centroid(self, value: Any) -> npt.NDArray[np.float32]:
        arr = np.ascontiguousarray(value, dtype=np.float32)
        if arr.size != self.dim:
            raise ValueError(f"centroid must have {self.dim} elements, got {arr.size}")
        arr = arr.reshape(self.dim)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("centroid must contain only finite float32 values")
        return arr

    def _load_centroid_file(self) -> npt.NDArray[np.float32]:
        raw = _read_bytes_nofollow(self.centroid_path)
        if len(raw) != self.dim * 4:
            raise ValueError("Corrupted centroid.bin: unexpected size")
        arr = np.frombuffer(raw, dtype=np.float32).copy()
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Corrupted centroid.bin: non-finite float32 values")
        return arr

    def _resolve_centroid(self, passed: dict[str, Any], raw: dict[str, Any] | None) -> npt.NDArray[np.float32] | None:
        explicit_given = "centroid" in passed
        value = passed.get("centroid")
        if value is not None and not self.rabitq:
            raise ValueError("centroid requires rabitq=True")
        has_file = self.centroid_path.is_file()

        if raw is None:
            if has_file and self._sql_rows() > 0:
                raise ValueError("centroid.bin exists without meta.json on a non-empty store")
            if value is not None:
                arr = self._coerce_centroid(value)
                _atomic_write_bytes(self.centroid_path, arr.tobytes())
                return arr
            if has_file:
                self.centroid_path.unlink()
            return None

        stored_has = bool(raw.get("has_centroid", has_file))
        if stored_has and not has_file:
            raise ValueError("meta.json reports a centroid but centroid.bin is missing")
        if has_file and not stored_has:
            raise ValueError("centroid.bin present but meta.json reports has_centroid=false")
        stored_arr = self._load_centroid_file() if stored_has else None

        result: npt.NDArray[np.float32] | None
        if not explicit_given:
            result = stored_arr
        elif value is None:
            if stored_arr is not None:
                raise ValueError("centroid=None conflicts with the centroid stored in this index")
            result = None
        else:
            arr = self._coerce_centroid(value)
            if stored_arr is not None:
                if float(np.max(np.abs(arr - stored_arr))) > 1e-5:
                    raise ValueError("centroid conflicts with the centroid stored in centroid.bin")
                result = stored_arr
            else:
                if self._sql_rows() > 0:
                    raise ValueError("cannot attach a centroid to a non-empty store")
                _atomic_write_bytes(self.centroid_path, arr.tobytes())
                result = arr
        if result is not None and not self.rabitq:
            raise ValueError("centroid requires rabitq=True")
        return result

    def _init_schema(self) -> None:
        self.conn.execute("PRAGMA trusted_schema = OFF")
        self.conn.execute("PRAGMA cell_size_check = ON")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS docs ("
            " idx INTEGER PRIMARY KEY,"
            " doc_id TEXT UNIQUE NOT NULL,"
            " code INTEGER NOT NULL DEFAULT 0,"
            " year INTEGER NOT NULL DEFAULT 0,"
            " title TEXT NOT NULL DEFAULT '',"
            " body TEXT NOT NULL DEFAULT '',"
            " meta_json TEXT NOT NULL DEFAULT '{}'"
            ")"
        )
        self.conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5( title, body, content='docs', content_rowid='idx')"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS store_state ( id INTEGER PRIMARY KEY CHECK(id = 1), n_rows INTEGER NOT NULL)"
        )
        self.conn.execute(
            "INSERT OR IGNORE INTO store_state(id, n_rows) VALUES (1, (SELECT COALESCE(MAX(idx) + 1, 0) FROM docs))"
        )
        self.conn.commit()

    def _sql_rows(self) -> int:
        row = self.conn.execute("SELECT n_rows FROM store_state WHERE id = 1").fetchone()
        return int(row[0]) if row is not None else 0

    def _begin(self) -> None:
        if self.conn.in_transaction:
            self.conn.rollback()
        self.conn.execute("BEGIN IMMEDIATE")

    def _docs_idx_subset(self, idxs: Sequence[int]) -> set[int]:
        found: set[int] = set()
        for s in range(0, len(idxs), _SQL_CHUNK):
            chunk = list(idxs[s : s + _SQL_CHUNK])
            ph = ",".join("?" for _ in chunk)
            rows = self.conn.execute(f"SELECT idx FROM docs WHERE idx IN ({ph})", chunk).fetchall()
            found.update(int(r[0]) for r in rows)
        return found

    def _find_rows(self, doc_ids: Sequence[str]) -> dict[str, tuple[int, str, str]]:
        found: dict[str, tuple[int, str, str]] = {}
        uniq = list(dict.fromkeys(doc_ids))
        for s in range(0, len(uniq), _SQL_CHUNK):
            chunk = uniq[s : s + _SQL_CHUNK]
            ph = ",".join("?" for _ in chunk)
            rows = self.conn.execute(
                f"SELECT idx, doc_id, title, body FROM docs WHERE doc_id IN ({ph})",
                chunk,
            ).fetchall()
            for idx, did, title, body in rows:
                found[str(did)] = (int(idx), str(title), str(body))
        return found

    def _sql_remove_rows(self, rows: Sequence[tuple[int, str, str]]) -> None:
        if not rows:
            return
        self.conn.executemany(
            "INSERT INTO docs_fts(docs_fts, rowid, title, body) VALUES('delete', ?, ?, ?)",
            [(idx, title, body) for idx, title, body in rows],
        )
        self.conn.executemany("DELETE FROM docs WHERE idx = ?", [(idx,) for idx, _, _ in rows])

    def _sql_commit_insert(
        self,
        stale: Sequence[tuple[int, str, str]],
        rows: Sequence[tuple[Any, ...]],
        n_rows: int,
    ) -> None:
        self._begin()
        self._sql_remove_rows(stale)
        self.conn.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?,?)", rows)
        self.conn.executemany(
            "INSERT INTO docs_fts(rowid, title, body) VALUES (?,?,?)",
            [(r[0], r[4], r[5]) for r in rows],
        )
        self.conn.execute("UPDATE store_state SET n_rows = ? WHERE id = 1", (n_rows,))
        self.conn.commit()

    def _pwrite_flags(self, pairs: Sequence[tuple[int, int]]) -> None:
        if not pairs:
            return
        _reject_symlink(self.deleted_path)
        fd = os.open(self.deleted_path, os.O_WRONLY | _O_NOFOLLOW)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Refusing non-regular file in index store: {self.deleted_path}")
            for idx, flag in pairs:
                os.pwrite(fd, bytes((flag,)), int(idx))
            os.fsync(fd)
        finally:
            os.close(fd)

    def _row_layout(self) -> list[tuple[Path, int]]:
        layout: list[tuple[Path, int]] = [
            (self.bits_path, self._bytes_per_code),
            (self.codes_path, 1),
            (self.years_path, 2),
        ]
        if self.rabitq:
            layout.append((self.factors_path, 4))
            if self.centroid is not None:
                layout.append((self.proj_mu_path, 4))
        if self.store_int8:
            layout.append((self.int8_path, self.dim))
        if self.bits_per_dim == 4:
            layout.append((self.lo2_path, self._bytes_per_code))
            layout.append((self.f_fine_path, 4))
        if self.type_bits_path.is_file():
            layout.append((self.type_bits_path, 4))
        if self.dates_path.is_file():
            layout.append((self.dates_path, 4))
        return layout

    @contextlib.contextmanager
    def _dir_lock(self) -> Iterator[None]:
        if os.name != "posix":
            yield
            return
        import fcntl

        _reject_symlink(self.lock_path)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | _O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _rotation_tag(self) -> str:
        if not self.hadamard or self.rotation_rounds <= 0:
            return "none"
        return HADAMARD_ROTATION_V2_TAG if self.rotation_rounds >= 2 else HADAMARD_ROTATION_TAG

    def _nominal_bytes_per_vector(self) -> int:
        total = self._bytes_per_code + 4
        if self.rabitq:
            total += 4
            if self.centroid is not None:
                total += 4
        if self.bits_per_dim == 4:
            total += self._bytes_per_code + 4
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

    def _recover_and_sync(self) -> None:
        layout = self._row_layout()
        sql_n = self._sql_rows()
        sizes = [_rows_on_disk(p, stride) for p, stride in layout]
        if self.deleted_path.is_file():
            n_committed = min([sql_n, *sizes, _rows_on_disk(self.deleted_path, 1)])
        else:
            n_committed = min([sql_n, *sizes])
            _atomic_write_bytes(self.deleted_path, bytes(n_committed))
        for p, stride in layout:
            _truncate_nofollow(p, n_committed * stride)
        _truncate_nofollow(self.deleted_path, n_committed)

        flags = np.frombuffer(_read_bytes_nofollow(self.deleted_path), dtype=np.uint8)[:n_committed]
        tomb = [int(i) for i in np.flatnonzero(flags)]
        pending = self._docs_idx_subset(tomb)
        self._pwrite_flags([(i, 0) for i in tomb if i in pending])

        stale = [
            (int(idx), str(title), str(body))
            for idx, title, body in self.conn.execute(
                "SELECT idx, title, body FROM docs WHERE idx >= ?", (n_committed,)
            ).fetchall()
        ]
        if stale or sql_n != n_committed:
            try:
                self._begin()
                self._sql_remove_rows(stale)
                self.conn.execute("UPDATE store_state SET n_rows = ? WHERE id = 1", (n_committed,))
                self.conn.commit()
            except Exception:
                with contextlib.suppress(Exception):
                    self.conn.rollback()
                raise

        if not self.meta_path.is_file() or self._meta_n_docs != n_committed:
            self._write_meta(n_committed)
            self._meta_n_docs = n_committed

    def _validate_loaded_arrays(self) -> None:
        for name, arr in (("factors", self.factors), ("proj_mu", self.proj_mu), ("f_fine", self.f_fine)):
            if arr is not None and arr.size and not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Corrupted index store: non-finite values in {name}")

    def _build_packed(self, n: int) -> npt.NDArray[np.uint8] | None:
        if not (self._packed_fastscan and self.rabitq):
            return None
        if n == 0:
            return np.empty(0, dtype=np.uint8)
        packed = fastscan_pack_blocks(np.ascontiguousarray(self.bits), use_native=True)
        return np.ascontiguousarray(packed, dtype=np.uint8).reshape(-1)

    def _close_arrays(self) -> None:
        _close_mmap_arrays(
            (
                self.bits,
                self.factors,
                self.proj_mu,
                self.int8,
                self.codes,
                self.years,
                self.type_bits,
                self.dates,
                self.lo2_codes,
                self.f_fine,
                self.deleted,
            )
        )

    def _reload_unlocked(self) -> int:
        self._close_arrays()
        layout = self._row_layout()
        sql_n = self._sql_rows()
        sizes = [_rows_on_disk(p, stride) for p, stride in layout]
        if self.deleted_path.is_file():
            n = min([sql_n, *sizes, _rows_on_disk(self.deleted_path, 1)])
        else:
            n = min([sql_n, *sizes])
        bpv = self._bytes_per_code
        self.n = n
        if n == 0:
            self.bits = np.empty((0, bpv), dtype=np.uint8)
            self.codes = np.empty(0, dtype=np.uint8)
            self.years = np.empty(0, dtype=np.int16)
            self.type_bits = np.empty(0, dtype=np.uint32) if self.type_bits_path.is_file() else None
            self.dates = np.empty(0, dtype=np.int32) if self.dates_path.is_file() else None
            self.factors = np.empty(0, dtype=np.float32) if self.rabitq else None
            self.proj_mu = np.empty(0, dtype=np.float32) if (self.rabitq and self.centroid is not None) else None
            self.int8 = np.empty((0, self.dim), dtype=np.int8) if self.store_int8 else None
            self.lo2_codes = np.empty((0, bpv), dtype=np.uint8) if self.bits_per_dim == 4 else None
            self.f_fine = np.empty(0, dtype=np.float32) if self.bits_per_dim == 4 else None
            self.deleted = np.empty(0, dtype=np.uint8)
            self._n_deleted = 0
            self._packed_codes = self._build_packed(0)
        else:
            self.bits = np.memmap(self.bits_path, dtype=np.uint8, mode="r", shape=(n, bpv))
            self.codes = np.memmap(self.codes_path, dtype=np.uint8, mode="r", shape=(n,))
            self.years = np.memmap(self.years_path, dtype=np.int16, mode="r", shape=(n,))
            self.type_bits = (
                np.memmap(self.type_bits_path, dtype=np.uint32, mode="r", shape=(n,))
                if self.type_bits_path.is_file()
                else None
            )
            self.dates = (
                np.memmap(self.dates_path, dtype=np.int32, mode="r", shape=(n,)) if self.dates_path.is_file() else None
            )
            self.factors = np.memmap(self.factors_path, dtype=np.float32, mode="r", shape=(n,)) if self.rabitq else None
            self.proj_mu = (
                np.memmap(self.proj_mu_path, dtype=np.float32, mode="r", shape=(n,))
                if (self.rabitq and self.centroid is not None)
                else None
            )
            self.int8 = (
                np.memmap(self.int8_path, dtype=np.int8, mode="r", shape=(n, self.dim)) if self.store_int8 else None
            )
            self.lo2_codes = (
                np.memmap(self.lo2_path, dtype=np.uint8, mode="r", shape=(n, bpv)) if self.bits_per_dim == 4 else None
            )
            self.f_fine = (
                np.memmap(self.f_fine_path, dtype=np.float32, mode="r", shape=(n,)) if self.bits_per_dim == 4 else None
            )
            if self.deleted_path.is_file():
                self.deleted = np.memmap(self.deleted_path, dtype=np.uint8, mode="r", shape=(n,))
            else:
                self.deleted = np.zeros(n, dtype=np.uint8)
            self._n_deleted = int(np.count_nonzero(self.deleted))
            self._packed_codes = self._build_packed(n)
        if self._scratch.size < n:
            self._scratch = np.empty(n, dtype=np.uint16)
        return n

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("HadamardStore is closed")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            retired: tuple[Any, ...] = (
                self.bits,
                self.factors,
                self.proj_mu,
                self.int8,
                self.codes,
                self.years,
                self.type_bits,
                self.dates,
                self.lo2_codes,
                self.f_fine,
                self.deleted,
            )
            self.bits = np.empty((0, self._bytes_per_code), dtype=np.uint8)
            self.factors = None
            self.proj_mu = None
            self.int8 = None
            self.lo2_codes = None
            self.f_fine = None
            self.codes = np.empty(0, dtype=np.uint8)
            self.years = np.empty(0, dtype=np.int16)
            self.type_bits = None
            self.dates = None
            self.deleted = np.empty(0, dtype=np.uint8)
            self._packed_codes = None
            self._scratch = np.empty(0, dtype=np.uint16)
            self._n_deleted = 0
            self.n = 0
            _close_mmap_arrays(retired)
            with contextlib.suppress(Exception):
                self.conn.close()

    def reload_tail(self) -> int:
        with self._lock:
            self._ensure_open()
            return self._reload_unlocked()

    def add(
        self,
        doc_ids: Sequence[str],
        vectors: npt.NDArray[np.float32],
        *,
        titles: Sequence[str | None] | None = None,
        bodies: Sequence[str | None] | None = None,
        metadata: Sequence[dict[str, Any] | None] | None = None,
        codes: Sequence[int] | None = None,
        years: Sequence[int] | None = None,
        type_bits: Sequence[int] | None = None,
        dates: Sequence[int] | None = None,
        on_duplicate: Literal["skip", "update", "error"] = "skip",
    ) -> int:
        self._ensure_open()
        if on_duplicate not in ("skip", "update", "error"):
            raise ValueError(f"on_duplicate must be 'skip', 'update', or 'error', got {on_duplicate!r}")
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
            ("type_bits", type_bits),
            ("dates", dates),
        ):
            if opt_seq is not None and len(opt_seq) != m:
                raise ValueError(f"{opt_name} length {len(opt_seq)} != doc_ids length {m}")

        code_vals = [_checked_int(c, 0, 255, "code", "uint8") for c in codes] if codes is not None else [0] * m
        year_vals = [_checked_int(y, -32768, 32767, "year", "int16") for y in years] if years is not None else [0] * m
        type_bit_vals = (
            [_checked_int(t, 0, 0xFFFFFFFF, "type_bits", "uint32") for t in type_bits]
            if type_bits is not None
            else [0] * m
        )
        date_vals = (
            [_checked_int(d, -2147483648, 2147483647, "dates", "int32") for d in dates]
            if dates is not None
            else [0] * m
        )
        str_ids = [str(d) for d in doc_ids]

        with self._dir_lock(), self._lock:
            self._ensure_open()
            self._reload_unlocked()
            found = self._find_rows(str_ids)
            if on_duplicate == "error" and (found or len(set(str_ids)) != m):
                raise ValueError("duplicate doc_id in add(): doc_id already exists or repeats within the batch")

            keep: list[int] = []
            if on_duplicate == "update":
                last = {did: i for i, did in enumerate(str_ids)}
                keep = sorted(last.values())
            else:
                seen: set[str] = set()
                for i, did in enumerate(str_ids):
                    if did in found or did in seen:
                        continue
                    seen.add(did)
                    keep.append(i)
            if not keep:
                return 0

            stale = list(found.values()) if on_duplicate == "update" else []
            base = self.n
            k = len(keep)
            new_n = base + k
            keep_vecs = np.ascontiguousarray(vecs[np.asarray(keep, dtype=np.int64)])
            files = self._encode_files(keep_vecs)
            files[self.codes_path] = np.asarray([code_vals[i] for i in keep], dtype=np.uint8).tobytes()
            files[self.years_path] = np.asarray([year_vals[i] for i in keep], dtype=np.int16).tobytes()
            created_sidecars: list[Path] = []
            if type_bits is not None or self.type_bits_path.is_file():
                if not self.type_bits_path.is_file():
                    _atomic_write_bytes(self.type_bits_path, bytes(base * 4))
                    created_sidecars.append(self.type_bits_path)
                files[self.type_bits_path] = np.asarray([type_bit_vals[i] for i in keep], dtype=np.uint32).tobytes()
            if dates is not None or self.dates_path.is_file():
                if not self.dates_path.is_file():
                    _atomic_write_bytes(self.dates_path, bytes(base * 4))
                    created_sidecars.append(self.dates_path)
                files[self.dates_path] = np.asarray([date_vals[i] for i in keep], dtype=np.int32).tobytes()
            files[self.deleted_path] = bytes(k)
            rows = [
                (
                    base + j,
                    str_ids[i],
                    code_vals[i] if codes is not None else 0,
                    year_vals[i] if years is not None else 0,
                    "" if titles is None or titles[i] is None else str(titles[i]),
                    "" if bodies is None or bodies[i] is None else str(bodies[i]),
                    "{}" if metadata is None or metadata[i] is None else json.dumps(metadata[i], ensure_ascii=False),
                )
                for j, i in enumerate(keep)
            ]

            sizes_before = {p: _file_size(p) for p in files}
            tomb_prev = [(idx, int(self.deleted[idx])) for idx, _, _ in stale]
            try:
                self._pwrite_flags([(idx, 1) for idx, _, _ in stale])
                for p, data in files.items():
                    _append_bytes_nofollow(p, data)
                self._sql_commit_insert(stale, rows, new_n)
            except Exception:
                with contextlib.suppress(Exception):
                    self.conn.rollback()
                for p, sz in sizes_before.items():
                    with contextlib.suppress(OSError, ValueError):
                        _truncate_nofollow(p, sz)
                for p in created_sidecars:
                    with contextlib.suppress(OSError):
                        p.unlink(missing_ok=True)
                with contextlib.suppress(OSError, ValueError):
                    self._pwrite_flags(tomb_prev)
                raise
            with contextlib.suppress(OSError):
                self._write_meta(new_n)
            self._reload_unlocked()
        return k

    def _encode_files(self, vecs: npt.NDArray[np.float32]) -> dict[Path, bytes]:
        files: dict[Path, bytes] = {}
        if self.bits_per_dim == 4:
            enc4 = encode_rabitq_4bit_split(
                vecs,
                centroid=self.centroid,
                hadamard=self.rotation_rounds,
                seed=self.rotation_seed,
            )
            k = int(vecs.shape[0])
            bpv = self._bytes_per_code
            hi2 = np.ascontiguousarray(enc4.packed_hi2.transpose(0, 2, 1).reshape(-1, bpv)[:k], dtype=np.uint8)
            files[self.bits_path] = hi2.tobytes()
            files[self.lo2_path] = np.ascontiguousarray(enc4.lo2_codes, dtype=np.uint8).tobytes()
            files[self.f_fine_path] = np.asarray(enc4.f_fine, dtype=np.float32).tobytes()
            factors: npt.NDArray[np.float32] = np.asarray(enc4.f_coarse, dtype=np.float32)
            proj: npt.NDArray[np.float32] | None = enc4.proj_mu
        else:
            enc = (
                encode_rabitq_1bit(vecs, centroid=self.centroid, hadamard=self.rotation_rounds, seed=self.rotation_seed)
                if self.bits_per_dim == 1
                else encode_rabitq_2bit(
                    vecs, centroid=self.centroid, hadamard=self.rotation_rounds, seed=self.rotation_seed
                )
            )
            files[self.bits_path] = np.ascontiguousarray(enc.codes, dtype=np.uint8).tobytes()
            factors = np.asarray(enc.factors, dtype=np.float32)
            proj = enc.proj_mu
        if self.rabitq:
            files[self.factors_path] = factors.tobytes()
            if self.centroid is not None:
                if proj is None:
                    raise ValueError("encoder returned no proj_mu for a centroid store")
                files[self.proj_mu_path] = np.asarray(proj, dtype=np.float32).tobytes()
        if self.store_int8:
            i8, _ = quantize_int8(vecs)
            files[self.int8_path] = np.ascontiguousarray(i8, dtype=np.int8).tobytes()
        return files

    def delete(self, doc_ids: Sequence[str]) -> int:
        self._ensure_open()
        str_ids = [str(d) for d in doc_ids]
        if not str_ids:
            return 0
        with self._dir_lock(), self._lock:
            self._ensure_open()
            self._reload_unlocked()
            found = list(self._find_rows(str_ids).values())
            if not found:
                return 0
            prev = [(idx, int(self.deleted[idx])) for idx, _, _ in found]
            try:
                self._pwrite_flags([(idx, 1) for idx, _, _ in found])
                self._begin()
                self._sql_remove_rows(found)
                self.conn.commit()
            except Exception:
                with contextlib.suppress(Exception):
                    self.conn.rollback()
                with contextlib.suppress(OSError, ValueError):
                    self._pwrite_flags(prev)
                raise
            self._reload_unlocked()
            return len(found)

    def _matches_filters(
        self,
        idx: int,
        filter_code: int,
        min_year: int,
        max_year: int,
        allow_bitmap: npt.NDArray[np.uint8] | None = None,
        type_mask: int = 0,
        min_date: int = 0,
        max_date: int = 0,
    ) -> bool:
        if allow_bitmap is not None and ((int(allow_bitmap[idx >> 3]) >> (idx & 7)) & 1) == 0:
            return False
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
        if type_mask != 0 and (self.type_bits is None or (int(self.type_bits[idx]) & type_mask) == 0):
            return False
        if min_date != 0 or max_date != 0:
            if self.dates is None:
                return False
            d = int(self.dates[idx])
            if d == 0:
                return False
            if min_date != 0 and d < min_date:
                return False
            if max_date != 0 and d > max_date:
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
        row = np.asarray(self.bits[idx], dtype=np.uint8)
        if self.bits_per_dim == 1:
            unpacked = np.unpackbits(row, bitorder="little")[: self.dim]
            dot = float(np.dot(np.where(unpacked > 0, 1.0, -1.0).astype(np.float32), q_rot))
        elif self.bits_per_dim == 2:
            dot = float(np.dot(LLOYD2_LEVELS[_unpack_2bit(row, self.dim)], q_rot))
        else:
            hi = _unpack_2bit(row, self.dim)
            lo = (
                _unpack_2bit(np.asarray(self.lo2_codes[idx], dtype=np.uint8), self.dim)
                if self.lo2_codes is not None
                else hi
            )
            q4 = ((hi << np.uint8(2)) | lo).astype(np.uint8)
            dot = float(np.dot(LLOYD4_LEVELS[q4], q_rot))
        base = float(self.proj_mu[idx]) * b_q if self.proj_mu is not None else 0.0
        if self.bits_per_dim == 4 and self.f_fine is not None:
            est = base + float(self.f_fine[idx]) * dot
        elif self.factors is not None:
            est = base + float(self.factors[idx]) * dot
        else:
            default_scale = (
                1.25331414 / math.sqrt(float(self.dim))
                if self.bits_per_dim == 1
                else 1.0 / (0.88253 * math.sqrt(float(self.dim)))
            )
            est = base + default_scale * dot
        return est if math.isfinite(est) else -1e30

    def _query_frames(
        self, q_slice: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], float]:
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
        return q_unit, q_rot, b_q

    def _vector_topk(
        self,
        q_slice: npt.NDArray[np.float32],
        want_c: int,
        want_out: int,
        filter_code: int,
        min_year: int,
        max_year: int,
        allow_bitmap: npt.NDArray[np.uint8] | None = None,
        type_mask: int = 0,
        min_date: int = 0,
        max_date: int = 0,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        filter_codes = self.codes if filter_code != -1 else None
        years = self.years if (min_year > 0 or max_year > 0) else None
        has_general = allow_bitmap is not None or type_mask != 0 or min_date != 0 or max_date != 0
        if (self._packed_codes is not None and self._packed_fastscan and self.rabitq) or has_general:
            packed = (
                self._packed_codes
                if self._packed_codes is not None
                else np.ascontiguousarray(
                    fastscan_pack_blocks(np.ascontiguousarray(self.bits), use_native=True), dtype=np.uint8
                ).reshape(-1)
            )
            return rabitq_search_packed_topk(
                packed,
                self.n,
                q_slice,
                want_c,
                want_out,
                dim=self.dim,
                bits_per_dim=self.bits_per_dim,
                factors=self.factors,
                proj_mu=self.proj_mu,
                lo2_codes=self.lo2_codes,
                f_fine=self.f_fine,
                int8_vecs=self.int8,
                centroid=self.centroid,
                filter_codes=filter_codes,
                filter_mode=filter_code,
                years=years,
                min_year=min_year,
                max_year=max_year,
                allow_bitmap=allow_bitmap,
                type_bits=self.type_bits if type_mask != 0 else None,
                type_mask=type_mask,
                dates=self.dates if (min_date != 0 or max_date != 0) else None,
                min_date=min_date,
                max_date=max_date,
                hadamard=self.rotation_rounds,
                seed=self.rotation_seed,
                scratch=self._scratch,
            )
        return rabitq_search_topk(
            self.bits,
            q_slice,
            want_c,
            want_out,
            dim=self.dim,
            bits_per_dim=self.bits_per_dim,
            factors=self.factors,
            proj_mu=self.proj_mu,
            int8_vecs=self.int8,
            centroid=self.centroid,
            filter_codes=filter_codes,
            filter_mode=filter_code,
            years=years,
            min_year=min_year,
            max_year=max_year,
            hadamard=self.rotation_rounds,
            seed=self.rotation_seed,
            scratch=self._scratch,
        )

    def _fts_rowids(self, toks: Sequence[str]) -> list[int]:
        fts_q = " OR ".join(f'"{t}"' for t in toks)
        rows: list[tuple[Any, ...]] = []
        with contextlib.suppress(sqlite3.OperationalError):
            rows = self.conn.execute(
                "SELECT rowid, bm25(docs_fts) FROM docs_fts WHERE docs_fts MATCH ? ORDER BY bm25(docs_fts) LIMIT 64",
                (fts_q,),
            ).fetchall()
        return [int(r[0]) for r in rows]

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
        allow_bitmap: npt.NDArray[np.uint8] | None = None,
        type_mask: int = 0,
        min_date: int = 0,
        max_date: int = 0,
        cand_k: int = 256,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        if getattr(q_vec, "dtype", None) == object:
            raise TypeError("q_vec must be a numeric array, not dtype=object")
        q_arr = np.asarray(q_vec, dtype=np.float32)
        if q_arr.ndim == 2 and q_arr.shape[0] == 1:
            q_arr = q_arr[0]
        if q_arr.ndim != 1:
            raise ValueError(f"q_vec must be a single vector, got shape {q_arr.shape}")
        if q_arr.size != self.dim:
            raise ValueError(f"q_vec length {q_arr.size} != dim {self.dim}")
        q_slice = np.ascontiguousarray(q_arr, dtype=np.float32)
        if not bool(np.all(np.isfinite(q_slice))):
            raise ValueError("q_vec must contain only finite float32 values")
        if min_year < 0 or max_year < 0:
            raise ValueError("min_year and max_year must be non-negative")
        t_mask = _checked_int(type_mask, 0, 0xFFFFFFFF, "type_mask", "uint32")
        d_min = _checked_int(min_date, -2147483648, 2147483647, "min_date", "int32")
        d_max = _checked_int(max_date, -2147483648, 2147483647, "max_date", "int32")

        with self._lock:
            self._ensure_open()
            if self.n == 0 or top_k <= 0:
                return []
            if t_mask != 0 and self.type_bits is None:
                return []
            if (d_min != 0 or d_max != 0) and self.dates is None:
                return []
            bmp_c: npt.NDArray[np.uint8] | None = None
            if allow_bitmap is not None:
                bmp_c = np.ascontiguousarray(allow_bitmap, dtype=np.uint8).reshape(-1)
                req_bmp = (self.n + 7) // 8
                if bmp_c.size < req_bmp:
                    raise ValueError(f"allow_bitmap size {bmp_c.size} < required {req_bmp}")
            n_live = self.n - self._n_deleted
            if n_live <= 0:
                return []
            want_c = max(cand_k, top_k * 8)
            want_out = max(top_k * 2, 32)
            if self._n_deleted > 0:
                want_c = min(self.n, (want_c * self.n + n_live - 1) // n_live)
                want_out = min(self.n, (want_out * self.n + n_live - 1) // n_live)
            idxs, coss = self._vector_topk(
                q_slice, want_c, want_out, filter_code, min_year, max_year, bmp_c, t_mask, d_min, d_max
            )
            alive = self.deleted[idxs] == 0 if idxs.size else np.empty(0, dtype=np.bool_)
            scores: dict[int, float] = {}
            vec_rank: dict[int, int] = {}
            for rank, (i, c) in enumerate(zip(idxs[alive], coss[alive], strict=True), start=1):
                scores[int(i)] = float(c)
                vec_rank[int(i)] = rank
            fts_rank: dict[int, int] = {}
            fts_boost: dict[int, float] = {}

            bounded_text = query_text[:_MAX_QUERY_TEXT_CHARS]
            if bounded_text.strip() and (fusion == "rrf" or fts_weight > 0.0):
                toks = list(dict.fromkeys(_FTS_TOK_RE.findall(bounded_text.lower())))[:8]
                if toks:
                    fts_hits = self._fts_rowids(toks)
                    if fts_hits:
                        q_unit, q_rot, b_q = self._query_frames(q_slice)
                        filtered_rank = 0
                        for ri in fts_hits:
                            if not (0 <= ri < self.n) or int(self.deleted[ri]) != 0:
                                continue
                            if not self._matches_filters(
                                ri, filter_code, min_year, max_year, bmp_c, t_mask, d_min, d_max
                            ):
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

            hits: list[tuple[float, int, dict[str, Any]]] = []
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
                hit: dict[str, Any] = {
                    "doc_id": str(did),
                    "code": int(code),
                    "year": int(year),
                    "title": str(title),
                    "body": str(body),
                    "metadata": parsed_meta,
                    "vec_cos": round(vec_cos, 4),
                    "score": round(final_score, 6 if fusion == "rrf" else 4),
                }
                if self.type_bits is not None:
                    hit["type_bits"] = int(self.type_bits[i])
                if self.dates is not None:
                    hit["date"] = int(self.dates[i])
                hits.append((final_score, i, hit))
        hits.sort(key=lambda t: (-t[0], t[1]))
        return [h[2] for h in hits[:top_k]]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_open()
            paths = [p for p, _ in self._row_layout()] + [self.deleted_path]
            vec_bytes = sum(p.stat().st_size for p in paths if p.is_file() and not p.is_symlink())
            db_bytes = self.db_path.stat().st_size if (self.db_path.is_file() and not self.db_path.is_symlink()) else 0
            n_live = self.n - self._n_deleted
            return {
                "n_vectors": n_live,
                "n_live": n_live,
                "n_deleted": self._n_deleted,
                "n_rows": self.n,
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
