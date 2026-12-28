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
_FAILED = object()
_FAILED_BUILDS: dict[tuple[Path, str], object] = {}
_NATIVE_FLAGS = ("-march=native", "-mcpu=native")


def _host_cpu_identity() -> str:
    try:
        if sys.platform == "darwin":
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return proc.stdout.strip() if proc.returncode == 0 else ""
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.partition(":")[2].strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    return ""


_HOST_CPU = _host_cpu_identity()


def resolve_rotation_seed(seed: int | None) -> int:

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

    resolved = resolve_rotation_seed(seed)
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


_PACKAGED_LIB = Path(__file__).resolve().parent / f"_libhadamard_index{_shared_ext()}"


def _native_arch_flag() -> str:
    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return "-mcpu=native"
    return "-march=native"


def _compiler_spec() -> tuple[str | None, tuple[str, ...]]:
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    flags: list[str] = ["-O3", "-std=c99", "-shared", "-fPIC"]
    if os.environ.get("HADAMARD_PORTABLE") != "1":
        flags.append(_native_arch_flag())
    elif platform.machine().lower() in ("x86_64", "amd64"):
        flags.append("-mssse3")
    if not sys.platform.startswith("win"):
        flags.append("-fstack-protector-strong")
    return cc, tuple(flags)


def _source_digest(cc: str, flags: tuple[str, ...]) -> str:
    parts = [
        _C_SRC.read_bytes(),
        cc.encode(),
        " ".join(flags).encode(),
        f"{sys.platform}:{platform.machine()}".encode(),
    ]
    if any(flag in _NATIVE_FLAGS for flag in flags):
        parts.append(_HOST_CPU.encode())
    return hashlib.sha256(b"\0".join(parts)).hexdigest()[:16]


def _is_safe_cache_dir(cdir: Path) -> bool:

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


def _is_safe_packaged_lib(path: Path) -> bool:

    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return False
    return not (os.name == "posix" and (st.st_mode & 0o022) != 0)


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


@contextlib.contextmanager
def _dir_lock(cdir: Path, digest: str) -> Iterator[None]:
    if os.name != "posix":
        yield
        return
    import fcntl

    fd = os.open(
        cdir / f".hadamard-{digest}.lock",
        os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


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

    lib.rabitq_search_packed_filtered_topk.argtypes = [
        p,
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
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ci,
        sz,
        sz,
        p,
        p,
        p,
    ]
    lib.rabitq_search_packed_filtered_topk.restype = sz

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


def _open_lib(path: Path) -> Any | None:
    try:
        lib = ctypes.CDLL(str(path))
        _bind_abi(lib)
    except (OSError, AttributeError):
        return None
    return lib


def _compile_into(
    cc: str,
    flags: tuple[str, ...],
    cdir: Path,
    digest: str,
    ext: str,
    lib_path: Path,
    hash_path: Path,
) -> str | None:
    tmp_lib: Path | None = None
    tmp_hash: Path | None = None
    try:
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
        return bin_sha
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        for stale in (tmp_lib, tmp_hash):
            if stale is not None:
                with contextlib.suppress(OSError):
                    stale.unlink(missing_ok=True)


def _build_or_reuse(cc: str, flags: tuple[str, ...], cdir: Path, digest: str, ext: str) -> Path | None:
    lib_path = cdir / f"libhadamard_fastscan-{digest}{ext}"
    hash_path = cdir / f"libhadamard_fastscan-{digest}.sha256"
    expected = _read_hash_sidecar(hash_path)
    if expected is None or not _is_safe_lib_file(lib_path, expected):
        expected = _compile_into(cc, flags, cdir, digest, ext, lib_path, hash_path)
        if expected is None:
            return None
    if not _is_safe_lib_file(lib_path, expected):
        return None
    return lib_path


def _load_from_cache_dir(cc: str, flags: tuple[str, ...], cdir: Path, digest: str) -> Any | None:
    try:
        cdir.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            os.chmod(cdir, 0o700)
        if not _is_safe_cache_dir(cdir):
            return None
        with _dir_lock(cdir, digest):
            lib_path = _build_or_reuse(cc, flags, cdir, digest, _shared_ext())
            if lib_path is None:
                return None
            return _open_lib(lib_path)
    except OSError:
        return None


def load_native_lib(cache_dir: Path | None = None) -> Any | None:

    if cache_dir is None:
        with _LIB_LOCK:
            cached = _LIB_CACHE.get(_PACKAGED_LIB)
            if cached is not None:
                return cached
            if _FAILED_BUILDS.get((_PACKAGED_LIB, "")) is not _FAILED and _is_safe_packaged_lib(_PACKAGED_LIB):
                lib = _open_lib(_PACKAGED_LIB)
                if lib is not None:
                    _LIB_CACHE[_PACKAGED_LIB] = lib
                    return lib
                _FAILED_BUILDS[(_PACKAGED_LIB, "")] = _FAILED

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
        key = (cdir, _source_digest(cc, flags))
        if _FAILED_BUILDS.get(key) is _FAILED:
            return None
        lib = _load_from_cache_dir(cc, flags, cdir, key[1])
        if lib is None:
            _FAILED_BUILDS[key] = _FAILED
            return None
        _LIB_CACHE[cdir] = lib
        return lib


def native_scan_available(cache_dir: Path | None = None) -> bool:

    return load_native_lib(cache_dir) is not None
