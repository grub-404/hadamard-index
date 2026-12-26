"""C99 / ARM64 NEON shared-library loader and ctypes ABI bindings."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

_C_SRC = Path(__file__).resolve().parent / "_fastscan.c"
_LIB_CACHE: dict[Path, Any] = {}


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
    return cc, ("-O3", "-std=c99", "-shared", "-fPIC", arch_flag)


def _bind_abi(lib: Any) -> None:
    p = ctypes.c_void_p
    sz = ctypes.c_size_t
    ci = ctypes.c_int

    lib.hadamard_rotate_f32.argtypes = [p, p, sz]
    lib.hadamard_rotate_f32.restype = ci

    lib.hadamard_rotate_ex_f32.argtypes = [p, p, sz, ci]
    lib.hadamard_rotate_ex_f32.restype = ci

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
    """Compile (on first use) and load the native C99/NEON fastscan shared library."""
    cdir = (cache_dir or _default_cache_dir()).resolve()
    cached = _LIB_CACHE.get(cdir)
    if cached is not None:
        return cached
    if not _C_SRC.is_file():
        return None
    cc, flags = _compiler_spec()
    if not cc:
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
    if not lib_path.is_file():
        tmp_path = cdir / f".libhadamard_fastscan-{digest}.{os.getpid()}.{threading.get_ident()}{ext}"
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                [cc, *flags, str(_C_SRC), "-o", str(tmp_path), "-lm"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0 or not tmp_path.is_file():
                tmp_path.unlink(missing_ok=True)
                return None
            tmp_path.replace(lib_path)
        except (OSError, subprocess.SubprocessError):
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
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
