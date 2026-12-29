from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


def _shared_ext() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform.startswith("win"):
        return ".dll"
    return ".so"


class CustomHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        self._built: Path | None = None
        if os.environ.get("HADAMARD_BUILD_EXT") != "1":
            return

        root = Path(self.root)
        src = root / "src" / "hadamard_index" / "_fastscan.c"
        out = root / "src" / "hadamard_index" / f"_libhadamard_index{_shared_ext()}"
        cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
        if not cc:
            raise RuntimeError("HADAMARD_BUILD_EXT=1 requires a C compiler (clang, gcc, or cc) on PATH")

        flags = ["-O3", "-std=c99", "-shared", "-fPIC"]
        arch = platform.machine().lower()
        if sys.platform == "darwin":
            flags.extend(["-arch", arch, "-mmacosx-version-min=11.0"])
        elif arch in ("x86_64", "amd64"):
            flags.append("-mssse3")
        if not sys.platform.startswith("win"):
            flags.append("-fstack-protector-strong")
        subprocess.run([cc, *flags, str(src), "-o", str(out), "-lm"], check=True)
        self._built = out

        default_plat = (
            f"macosx_11_0_{arch}"
            if sys.platform == "darwin"
            else sysconfig.get_platform().replace("-", "_").replace(".", "_")
        )
        plat = os.environ.get("HADAMARD_WHEEL_PLAT") or default_plat
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{plat}"
        force_include: dict[str, str] = build_data.setdefault("force_include", {})
        force_include[str(out.relative_to(root))] = f"hadamard_index/{out.name}"

    def finalize(self, version: str, build_data: dict[str, Any], artifact_path: str) -> None:
        if self._built is not None:
            self._built.unlink(missing_ok=True)
            self._built = None
