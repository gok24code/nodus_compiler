from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path


RUNTIME_DIR = Path(__file__).resolve().parent
BUILD_DIR = RUNTIME_DIR / "build"


def get_shared_lib_name() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "libnodus.dylib"
    if sys_name == "Windows":
        return "nodus.dll"
    return "libnodus.so"


def get_shared_lib_path() -> Path:
    return BUILD_DIR / get_shared_lib_name()


def _needs_rebuild(out_lib: Path) -> bool:
    if not out_lib.is_file():
        return True
    lib_mtime = out_lib.stat().st_mtime
    for src in (
        RUNTIME_DIR / "nodus_runtime.h",
        RUNTIME_DIR / "nodus_runtime.c",
        RUNTIME_DIR / "nodus_host.h",
        RUNTIME_DIR / "nodus_host.c",
    ):
        if src.stat().st_mtime > lib_mtime:
            return True
    return False


def build_host_library(force: bool = False) -> Path:
    """
    runtime_c/nodus_runtime.c + runtime_c/nodus_host.c kaynaklarını mevcut işletim
    sistemi için (macOS .dylib, Linux .so, Windows .dll) paylaşımlı kütüphane
    olarak derler.
    """
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out_lib = get_shared_lib_path()
    if not force and not _needs_rebuild(out_lib):
        return out_lib

    srcs = [
        str(RUNTIME_DIR / "nodus_runtime.c"),
        str(RUNTIME_DIR / "nodus_host.c"),
    ]
    sys_name = platform.system()

    if sys_name == "Windows":
        if shutil.which("cl"):
            cmd = [
                "cl",
                "/nologo",
                "/O2",
                "/LD",
                f"/I{RUNTIME_DIR}",
                *srcs,
                f"/Fe:{out_lib}",
            ]
        else:
            cc = shutil.which("gcc") or shutil.which("clang")
            if not cc:
                raise RuntimeError("C derleyici bulunamadı (MSVC cl, gcc veya clang gerekli).")
            cmd = [
                cc,
                "-std=c99",
                "-O2",
                "-shared",
                "-I",
                str(RUNTIME_DIR),
                *srcs,
                "-o",
                str(out_lib),
            ]
    elif sys_name == "Darwin":
        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        if not cc:
            raise RuntimeError("C derleyici bulunamadı (cc/clang/gcc gerekli).")
        cmd = [
            cc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-dynamiclib",
            "-fPIC",
            "-I",
            str(RUNTIME_DIR),
            *srcs,
            "-o",
            str(out_lib),
        ]
    else:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("C derleyici bulunamadı (cc/gcc/clang gerekli).")
        cmd = [
            cc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-I",
            str(RUNTIME_DIR),
            *srcs,
            "-o",
            str(out_lib),
        ]

    subprocess.run(cmd, check=True)
    return out_lib


if __name__ == "__main__":
    lib_path = build_host_library(force=True)
    print(f"Derlendi: {lib_path}")
