"""C99 / ARM64 NEON shared-library loader and ctypes ABI bindings (hardened)."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

DEFAULT_ROTATION_SEED = 0x484144414D415244
_C_SRC = Path(__file__).resolve().parent / "_fastscan.c"
_LIB_CACHE: dict[Path, Any] = {}
_LIB_LOCK = threading.Lock()


def resolve_rotation_seed(seed: int | None) -> int:
    """Validate and resolve an optional 64-bit SplitMix64 rotation seed (None/0 -> default)."""
    if seed is None:
        return DEFAULT_ROTATION_SEED
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer or None, got {type(seed).__name__}")
    if seed == 0:
        return DEFAULT_ROTATION_SEED
    if not (0 <= seed < (1 << 64)):
        raise ValueError(f"seed must be an unsigned 64-bit integer, got {seed}")
    return seed


@contextlib.contextmanager
def scoped_native_seed(lib: Any, seed: int | None) -> Iterator[None]:
    """Temporarily set the native thread-local rotation seed for a single C call."""
    resolved = resolve_rotation_seed(seed)
    if resolved == DEFAULT_ROTATION_SEED:
        yield
        return
    prev = int(lib.hadamard_set_thread_seed(resolved))
    try:
        yield
    finally:
        lib.hadamard_set_thread_seed(prev)


def _default_cache_dir() -> Path:
    return Path.home() / ".cache" / "hadamard-index"


def _shared_ext() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform.startswith("win"):
        return ".dll"
    return ".so"


def _compiler_spec() -> tuple[str | None, tuple[str, ...]]:
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    arch_flag = "-mcpu=native" if sys.platform == "darwin" else "-march=native"
    flags: list[str] = ["-O3", "-std=c99", "-shared", "-fPIC", arch_flag]
    if not sys.platform.startswith("win"):
        flags.append("-fstack-protector-strong")
    return cc, tuple(flags)


def _is_safe_cache_dir(cdir: Path) -> bool:
    """Verify cache directory is not a symlink and not writable by group/others on POSIX."""
    if cdir.is_symlink():
        return False
    if not cdir.exists():
        return True
    if not cdir.is_dir():
        return False
    if os.name == "posix":
        try:
            st = os.lstat(cdir)
        except OSError:
            return False
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return False
        if st.st_uid != os.getuid():
            return False
        if (st.st_mode & 0o022) != 0:
            return False
    return True


def _is_safe_lib_file(path: Path, expected_sha256: str | None = None) -> bool:
    """Verify compiled shared library is a regular user-owned non-symlink file matching its hash sidecar."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return False
    if os.name == "posix":
        if st.st_uid != os.getuid():
            return False
        if (st.st_mode & 0o022) != 0:
            return False
    if expected_sha256 is not None:
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return False
        if actual != expected_sha256:
            return False
    return True


def _read_hash_sidecar(hash_path: Path) -> str | None:
    try:
        st = os.lstat(hash_path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return None
        if os.name == "posix" and (st.st_uid != os.getuid() or (st.st_mode & 0o022) != 0):
            return None
        raw = hash_path.read_text(encoding="utf-8").strip()
        if len(raw) == 64 and all(ch in "0123456789abcdef" for ch in raw):
            return raw
    except OSError:
        return None
    return None


def _bind_abi(lib: Any) -> None:
    p = ctypes.c_void_p
    sz = ctypes.c_size_t
    ci = ctypes.c_int
    u64 = ctypes.c_uint64

    lib.hadamard_set_thread_seed.argtypes = [u64]
    lib.hadamard_set_thread_seed.restype = u64

    lib.hadamard_get_thread_seed.argtypes = []
    lib.hadamard_get_thread_seed.restype = u64

    lib.hadamard_rotate_f32.argtypes = [p, p, sz]
    lib.hadamard_rotate_f32.restype = ci

    lib.hadamard_rotate_ex_f32.argtypes = [p, p, sz, ci]
    lib.hadamard_rotate_ex_f32.restype = ci

    lib.hadamard_rotate_seeded_f32.argtypes = [p, p, sz, ci, u64]
    lib.hadamard_rotate_seeded_f32.restype = ci

    lib.rabitq_encode_1bit.argtypes = [p, sz, sz, p, ci, p, p, p]
    lib.rabitq_encode_1bit.restype = ci

    lib.rabitq_encode_2bit.argtypes = [p, sz, sz, p, ci, p, p, p]
    lib.rabitq_encode_2bit.restype = ci

    lib.fastscan_pack_blocks.argtypes = [p, sz, sz, p]
    lib.fastscan_pack_blocks.restype = ci

    lib.rabitq_encode_subspace.argtypes = [p, sz, sz, ci, p, sz, ci, p, p, p]
    lib.rabitq_encode_subspace.restype = ci

    lib.rabitq_encode_4bit_split.argtypes = [p, sz, sz, p, p, sz, ci, p, p, p, p, p, p]
    lib.rabitq_encode_4bit_split.restype = ci

    lib.quantize_int8_rows.argtypes = [p, sz, sz, p, p]
    lib.quantize_int8_rows.restype = ci

    lib.rabitq_search_topk.argtypes = [
        p,
        p,
        p,
        p,
        p,
        p,
        sz,
        sz,
        ci,
        p,
        p,
        ci,
        ci,
        ci,
        ci,
        sz,
        sz,
        p,
        p,
        p,
    ]
    lib.rabitq_search_topk.restype = sz

    lib.rabitq_search_packed_topk.argtypes = [
        p,
        p,
        p,
        p,
        p,
        p,
        p,
        p,
        p,
        sz,
        sz,
        ci,
        p,
        p,
        p,
        sz,
        ci,
        ci,
        ci,
        ci,
        sz,
        sz,
        p,
        p,
        p,
    ]
    lib.rabitq_search_packed_topk.restype = sz

    lib.rabitq_ivf_search_topk.argtypes = [
        p,
        sz,
        p,
        p,
        p,
        p,
        p,
        p,
        p,
        p,
        p,
        sz,
        ci,
        p,
        sz,
        ci,
        sz,
        sz,
        p,
        p,
    ]
    lib.rabitq_ivf_search_topk.restype = sz

    lib.hamming_topk_u64.argtypes = [p, p, sz, p, ci, sz, p, p, p]
    lib.hamming_topk_u64.restype = sz

    lib.search_topk_u64_i8.argtypes = [
        p,
        p,
        p,
        p,
        sz,
        p,
        p,
        ci,
        ci,
        ci,
        ci,
        sz,
        sz,
        p,
        p,
        p,
    ]
    lib.search_topk_u64_i8.restype = sz


def load_native_lib(cache_dir: Path | None = None) -> Any | None:
    """Compile (on first use) and safely load the native C99/NEON fastscan shared library."""
    raw_dir = cache_dir or _default_cache_dir()
    if raw_dir.is_symlink():
        return None
    cdir = raw_dir.resolve()
    with _LIB_LOCK:
        cached = _LIB_CACHE.get(cdir)
        if cached is not None:
            return cached
        if not _C_SRC.is_file() or _C_SRC.is_symlink():
            return None
        cc, flags = _compiler_spec()
        if not cc:
            return None
        if not _is_safe_cache_dir(cdir):
            return None

        ext = _shared_ext()
        digest = hashlib.sha256(
            _C_SRC.read_bytes()
            + b"\0"
            + cc.encode()
            + b"\0"
            + " ".join(flags).encode()
            + b"\0"
            + f"{sys.platform}:{platform.machine()}".encode()
        ).hexdigest()[:16]
        lib_path = cdir / f"libhadamard_fastscan-{digest}{ext}"
        hash_path = cdir / f"libhadamard_fastscan-{digest}.sha256"

        expected_hash = _read_hash_sidecar(hash_path)
        need_compile = not (expected_hash is not None and _is_safe_lib_file(lib_path, expected_hash))

        if need_compile:
            tmp_lib: Path | None = None
            tmp_hash: Path | None = None
            try:
                cdir.mkdir(parents=True, exist_ok=True)
                if os.name == "posix":
                    os.chmod(cdir, 0o700)
                if not _is_safe_cache_dir(cdir):
                    return None
                fd, tmp_name = tempfile.mkstemp(prefix=f".hadamard-{digest}-", suffix=ext, dir=cdir)
                os.close(fd)
                tmp_lib = Path(tmp_name)
                proc = subprocess.run(
                    [cc, *flags, str(_C_SRC), "-o", str(tmp_lib), "-lm"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode != 0 or not tmp_lib.is_file() or tmp_lib.is_symlink():
                    tmp_lib.unlink(missing_ok=True)
                    return None
                if os.name == "posix":
                    os.chmod(tmp_lib, 0o700)
                bin_sha = hashlib.sha256(tmp_lib.read_bytes()).hexdigest()
                hfd, htmp_name = tempfile.mkstemp(prefix=f".hadamard-{digest}-", suffix=".sha256", dir=cdir)
                tmp_hash = Path(htmp_name)
                with os.fdopen(hfd, "w", encoding="utf-8") as hf:
                    hf.write(bin_sha + "\n")
                    hf.flush()
                    os.fsync(hf.fileno())
                if os.name == "posix":
                    os.chmod(tmp_hash, 0o600)
                tmp_lib.replace(lib_path)
                tmp_hash.replace(hash_path)
                expected_hash = bin_sha
            except (OSError, subprocess.SubprocessError):
                if tmp_lib is not None:
                    with contextlib.suppress(OSError):
                        tmp_lib.unlink(missing_ok=True)
                if tmp_hash is not None:
                    with contextlib.suppress(OSError):
                        tmp_hash.unlink(missing_ok=True)
                return None

        if not _is_safe_lib_file(lib_path, expected_hash):
            return None
        try:
            lib = ctypes.CDLL(str(lib_path))
            _bind_abi(lib)
        except (OSError, AttributeError):
            return None
        _LIB_CACHE[cdir] = lib
        return lib


def native_scan_available(cache_dir: Path | None = None) -> bool:
    """Return True if the C99/NEON fastscan library is compiled and loadable."""
    return load_native_lib(cache_dir) is not None
