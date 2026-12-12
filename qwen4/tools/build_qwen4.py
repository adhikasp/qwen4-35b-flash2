#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build qwen4-local from features.ini.

This is the only place that turns feature switches into CMake flags. The
engine's launch numbers stay in llmserver.json; this script only builds.

Output, always the same two paths:
    bin/strata.exe          the engine
    bin/strata.BUILD.json   commit, branch, build time, feature switches
plus the CUDA / MSVC runtime DLLs beside the exe, because the loader needs
them at startup. The old `artifacts/strata-qwen4-<commit>-avx.exe` naming is
gone on purpose: a hash in the file name is not a version, and a launch config
that points at one turns stale the moment someone rebuilds.

The overlay (this file, features.ini, patches/) lives in E:/qwen4/src/qwen4;
the engine source it builds is this same repository (engine/).

Usage:
    python src/qwen4/tools/build_qwen4.py
    python src/qwen4/tools/build_qwen4.py --build-dir E:/qwen4/build/qwen4-local
    python src/qwen4/tools/build_qwen4.py --configure-only
    python src/qwen4/tools/build_qwen4.py --fork D:/elsewhere/Strata
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

OVERLAY = Path(__file__).resolve().parents[1]
FORK = Path(os.environ.get("QWEN4_FORK", str(OVERLAY.parent))).resolve()
sys.path.insert(0, str(OVERLAY / "tools"))
from features import load  # noqa: E402

# Every QWEN4_BUILD_* key in features.ini must appear here; check_features.py
# uses this mapping as the control point.
BUILD_KEYS = {
    "QWEN4_BUILD_AVX": "GGML_AVX",
    "QWEN4_BUILD_AVX2": "GGML_AVX2",
    "QWEN4_BUILD_AVX512": "GGML_AVX512",
    "QWEN4_BUILD_AVX512_VBMI": "GGML_AVX512_VBMI",
    "QWEN4_BUILD_AVX512_VNNI": "GGML_AVX512_VNNI",
    "QWEN4_BUILD_AVX512_BF16": "GGML_AVX512_BF16",
}

PATCH_KEYS = {
    "QWEN4_PATCH_MSVC_FAR_STACK": "upstream PR #20: far macro + /STACK:33554432",
    "QWEN4_PATCH_DFLASH2_PREFILL_ALIAS": "alesha #18: prefill-head-alias with DFlash2",
    "QWEN4_PATCH_IQ4XS_FUSED_DOWN": "alesha #19: IQ4XS fused down (only for UD-IQ4_XS)",
    "QWEN4_PATCH_DFLASH2_SPLIT_TAPS": "alesha #21: DFlash2 taps on layer split",
}

# The toolchain. The owner's box has it vendored under F:/super/tools (the
# layout the paths below were written for); a stock Windows workstation has the
# same tools under Program Files, so every path falls back to the usual install
# when the vendored one is absent. Nothing is downloaded: a missing toolkit is a
# named error, not a silent scalar build.
TOOLS = Path(os.environ.get("QWEN4_TOOLS", "F:/super/tools"))
_PF = Path(os.environ.get("ProgramFiles", r"C:/Program Files"))
_PF86 = Path(os.environ.get("ProgramFiles(x86)", r"C:/Program Files (x86)"))
_MSVC_VER = os.environ.get("QWEN4_MSVC_VER", "14.44.35207")
_SDK_VER = os.environ.get("QWEN4_SDK_VER", "10.0.22621.0")
_CUDA_VER = os.environ.get("QWEN4_CUDA_VER", "13.5")


def _first_existing(*paths: Path) -> Path:
    """The first path that exists, else the first one (so an error names the vendored location)."""
    for p in paths:
        if p.exists():
            return p
    return paths[0]


MSVC = _first_existing(
    TOOLS / "msvc" / "VC" / "Tools" / "MSVC" / _MSVC_VER,
    _PF86 / "Microsoft Visual Studio" / "2022" / "BuildTools" / "VC" / "Tools" / "MSVC" / _MSVC_VER,
    _PF / "Microsoft Visual Studio" / "2022" / "Community" / "VC" / "Tools" / "MSVC" / _MSVC_VER,
)
SDK = _first_existing(TOOLS / "sdk" / "c", _PF86 / "Windows Kits" / "10")
SDKVER = _SDK_VER
CUDA = _first_existing(
    TOOLS / "cuda",
    _PF / "NVIDIA GPU Computing Toolkit" / "CUDA" / ("v" + _CUDA_VER),
)
NINJA = _first_existing(
    TOOLS / "ninja" / "ninja.exe",
    Path(os.environ.get("ProgramFiles", r"C:/Program Files")) / "CMake" / "bin" / "ninja.exe",
    Path("C:/tools/ninja/ninja.exe"),
)
# cmake: the vendored tree may carry its own, else the one on PATH.
CMAKE = _first_existing(TOOLS / "cmake" / "bin" / "cmake.exe", _PF / "CMake" / "bin" / "cmake.exe")


def _truthy(value: str) -> bool:
    return value.strip().lower() not in ("0", "false", "off", "no", "")


def _int(features: dict[str, str], key: str, default: int) -> int:
    try:
        return int(features.get(key, default))
    except ValueError:
        return default


def _sdk_version() -> str:
    """The SDK version directory to use, when the SDK is laid out by version.

    A stock install puts the headers under Include/<ver>/ and the import
    libraries under Lib/<ver>/; the vendored F:/super/tools/sdk/c tree flattens
    both and has no version directory at all. QWEN4_SDK_VER pins the version;
    when it is absent, the newest version directory that is actually there
    wins, so a machine with only 10.0.26100.0 still builds.
    """
    if (SDK / "Include" / SDKVER).is_dir():
        return SDKVER
    for parent in (SDK / "Include", SDK / "Lib"):
        if not parent.is_dir():
            continue
        versions = sorted((p.name for p in parent.iterdir() if p.is_dir()), reverse=True)
        if versions:
            return versions[0]
    return SDKVER


def _sdk_dirs() -> tuple[Path, list[Path], list[Path]]:
    """(bin root, include dirs, lib dirs) for either SDK layout.

    Versioned (real Windows Kits):
        bin/<ver>/x64, Include/<ver>/{um,shared,ucrt,winrt}, Lib/<ver>/{um,ucrt}/x64
    Flat (vendored tools/sdk/c):
        bin/x64, Include/{um,shared,ucrt,winrt}, {um,ucrt}/x64
    Getting this wrong is not a warning: link.exe dies with
    "LNK1104: cannot open file 'kernel32.lib'" while cmake configures.
    """
    ver = _sdk_version()
    include_root = SDK / "Include" / ver if (SDK / "Include" / ver).is_dir() else SDK / "Include"
    include_dirs = [include_root / name for name in ("um", "shared", "ucrt", "winrt")]
    uses_lib_subdir = (SDK / "Lib" / ver).is_dir()
    rooted_in_lib = uses_lib_subdir or (SDK / "Lib").is_dir()
    bases = [SDK / "Lib" / ver] if uses_lib_subdir else ([SDK / "Lib"] if rooted_in_lib else [SDK])
    lib_dirs: list[Path] = []
    for base in bases:
        for name in ("ucrt", "um"):
            d = base / name / "x64"
            lib_dirs.extend([d, d / "uwp"])
        if any(p.is_dir() for p in lib_dirs):
            break
    bin_dir = SDK / "bin" / ver / "x64"
    if not bin_dir.is_dir():
        bin_dir = SDK / "bin" / "x64"
    return bin_dir, [d for d in include_dirs if d.is_dir()], [d for d in lib_dirs if d.is_dir()]


def _env_for_msvc() -> dict[str, str]:
    env = os.environ.copy()
    sdk_bin, sdk_include, sdk_lib = _sdk_dirs()
    path = [
        str(MSVC / "bin" / "Hostx64" / "x64"),
        str(sdk_bin),
        str(CUDA / "bin"),
        str(NINJA.parent),
    ]
    env["PATH"] = ";".join(path + [env.get("PATH", "")])
    env["INCLUDE"] = ";".join([str(MSVC / "include"), *(str(d) for d in sdk_include)])
    env["LIB"] = ";".join([str(MSVC / "lib" / "x64"), *(str(d) for d in sdk_lib)])
    return env


def _arch_list(features: dict[str, str]) -> str:
    """QWEN4_BUILD_CUDA_ARCHS (numbers, ',' or space separated) -> the CMake list.

    features.ini treats ';' as a comment start, so the value is numbers only and
    the entries are joined here: "86" -> 86-real; "86 89" -> 86-real;89-real.
    QWEN4_BUILD_PTX = 1 adds the last arch's compute_<n> PTX, which is what lets a
    card newer than the machine code JIT instead of dying with
    "no kernel image is available for execution on the device".
    """
    archs = [a for a in re.split(r"[,\s]+", features.get("QWEN4_BUILD_CUDA_ARCHS", "89").strip()) if a]
    if not archs:
        archs = ["89"]
    out = [f"{a}-real" for a in archs]
    if _truthy(features.get("QWEN4_BUILD_PTX", "0")):
        out.append(f"{archs[-1]}-virtual")
    return ";".join(out)


def _cmake_args(features: dict[str, str], build_dir: Path) -> list[str]:
    args = [
        "-S", str(FORK / "engine"),
        "-B", str(build_dir),
        "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={NINJA}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={_arch_list(features)}",
        "-DSTRATA_GEOMETRY=q4_lite",
        f"-DSTRATA_WINDOW_MAX_T={_int(features, 'QWEN4_BUILD_WINDOW_MAX_T', 16)}",
        # QWEN4_BUILD_STACK_MB: the DFlash2 verify capture overflows the 1 MiB
        # Windows main-thread stack. Keep the linker flag even after PR #20 is
        # cherry-picked; it is harmless when the upstream CMake already adds it.
        "-DCMAKE_EXE_LINKER_FLAGS=/STACK:%d" % (_int(features, "QWEN4_BUILD_STACK_MB", 32) * 1024 * 1024),
    ]
    if MSVC.exists():
        cl = MSVC / "bin" / "Hostx64" / "x64" / "cl.exe"
        args += [f"-DCMAKE_C_COMPILER={cl}", f"-DCMAKE_CXX_COMPILER={cl}"]
    if (CUDA / "bin" / "nvcc.exe").exists():
        args.append(f"-DCMAKE_CUDA_COMPILER={CUDA / 'bin' / 'nvcc.exe'}")
    for key, cmake_var in BUILD_KEYS.items():
        args.append(f"-D{cmake_var}={'ON' if _truthy(features.get(key, '0')) else 'OFF'}")
    return args


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(FORK), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


# The engine always lands at bin/strata.exe: one fixed name, next to the DLLs
# it loads. The commit it was built from lives in bin/strata.BUILD.json, so a
# launch config, a batch file or a release script never has to guess a name.
BIN = FORK / "bin"


def _cuda_major() -> str:
    """The cuBLAS/cudart DLL major: CUDA 12.9 -> 13.5 ships cublas64_13.dll, not _12.

    Read from the toolkit directory (v13.5) so the staging follows whichever CUDA
    the build found; a flat vendored ../cuda has no version in its path, so nvcc
    names it instead.
    """
    m = re.search(r"[\\/](?:v)?(\d+)\.\d", str(CUDA))
    if m:
        return m.group(1)
    try:
        out = subprocess.run([str(CUDA / "bin" / "nvcc.exe"), "--version"], capture_output=True, text=True).stdout
        m = re.search(r"release (\d+)\.", out)
        if m:
            return m.group(1)
    except Exception:
        pass
    return "12"


_CUDA_MAJOR = _cuda_major()


def _cuda_dll_dir() -> Path:
    """Where the toolkit keeps cublas64_N.dll: bin/ (CUDA 12) or bin/x64/ (CUDA 13)."""
    for d in (CUDA / "bin", CUDA / "bin" / "x64"):
        if (d / f"cublas64_{_CUDA_MAJOR}.dll").is_file():
            return d
    return CUDA / "bin"


_CUDA_DLLS = _cuda_dll_dir()
RUNTIME_DLLS = {
    f"cublas64_{_CUDA_MAJOR}.dll": _CUDA_DLLS,
    f"cublasLt64_{_CUDA_MAJOR}.dll": _CUDA_DLLS,
    f"cudart64_{_CUDA_MAJOR}.dll": _CUDA_DLLS,
    "msvcp140.dll": Path(r"C:/Windows/System32"),
    "msvcp140_atomic_wait.dll": Path(r"C:/Windows/System32"),
    "vcruntime140.dll": Path(r"C:/Windows/System32"),
    "vcruntime140_1.dll": Path(r"C:/Windows/System32"),
}
# nvJitLink's file name carries its own version (nvJitLink_130_0.dll for CUDA 13.0),
# so it is globbed rather than named; absent on a toolkit that links it statically.
_NVJITLINK = sorted(_CUDA_DLLS.glob("nvJitLink*.dll")) if _CUDA_DLLS.is_dir() else []
RUNTIME_DLLS.update({p.name: _CUDA_DLLS for p in _NVJITLINK})


def _stage_runtime() -> list[str]:
    """Put the DLLs next to the exe. cublas64_12 loads cublasLt64_12 during
    loader startup, so a missing one is not a warning: the exe never runs."""
    BIN.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, folder in RUNTIME_DLLS.items():
        src, dst = folder / name, BIN / name
        if not src.exists():
            if not dst.exists():
                missing.append(str(src))
            continue
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
    return missing


def stage(exe: Path) -> Path:
    """bin/strata.exe <- the build output, DLLs beside it."""
    out = BIN / "strata.exe"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exe, out)
    missing = _stage_runtime()
    if missing:
        print("warning: runtime DLL left beside the exe is stale, not found at:\n  "
              + "\n  ".join(missing), file=sys.stderr)
    return out


def main(argv=None) -> int:
    global FORK
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default=os.environ.get("QWEN4_BUILD_DIR", "E:/qwen4/build/qwen4-local"))
    ap.add_argument("--configure-only", action="store_true")
    ap.add_argument("--section", default="common")
    ap.add_argument("--arch", default=None,
                    help="CUDA architectures to build for, numbers: '86' or '86 89' (overrides QWEN4_BUILD_CUDA_ARCHS)")
    ap.add_argument("--ptx", action="store_true",
                    help="also emit the last arch's PTX, so a newer card JITs (overrides QWEN4_BUILD_PTX)")
    ap.add_argument("--fork", default=str(FORK),
                    help="engine checkout to build (default: QWEN4_FORK or the repo root)")
    ns = ap.parse_args(argv)

    FORK = Path(ns.fork).resolve()
    if not (FORK / "engine" / "CMakeLists.txt").is_file():
        print(f"no engine source at {FORK}/engine", file=sys.stderr)
        return 2

    features, _ = load(OVERLAY / "features.ini", ns.section)
    if ns.arch:
        features["QWEN4_BUILD_CUDA_ARCHS"] = ns.arch
    if ns.ptx:
        features["QWEN4_BUILD_PTX"] = "1"
    build_dir = Path(ns.build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    env = _env_for_msvc()

    if not NINJA.exists():
        print(f"missing ninja: {NINJA}", file=sys.stderr)
        return 2

    print("feature build:", _git_head())
    for key, cmake_var in BUILD_KEYS.items():
        print(f"  {key:<30} {cmake_var}={features.get(key, '0')}")
    for key, note in PATCH_KEYS.items():
        print(f"  {key:<30} {features.get(key, '0')}  ({note})")

    args = _cmake_args(features, build_dir)
    cmake = str(CMAKE) if CMAKE.is_file() else "cmake"
    # list2cmdline: the paths contain spaces, so a plain " ".join() prints a
    # command line that looks broken even when the actual call is fine.
    print("cmake", subprocess.list2cmdline([cmake, *args]))
    rc = subprocess.call([cmake, *args], env=env)
    if rc != 0:
        return rc
    if ns.configure_only:
        return 0

    rc = subprocess.call(
        [str(CMAKE) if CMAKE.is_file() else "cmake", "--build", str(build_dir), "--target", "strata", "-j", "8"],
        env=env,
    )
    if rc != 0:
        return rc

    exe = build_dir / "strata.exe"
    if not exe.exists():
        print(f"build finished but {exe} is missing", file=sys.stderr)
        return 3
    out = stage(exe)
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "commit": _git_head(),
        "branch": subprocess.check_output(
            ["git", "-C", str(FORK), "rev-parse", "--abbrev-ref", "HEAD"], text=True
        ).strip(),
        "build_dir": str(build_dir),
        "artifact": "bin/strata.exe",
        "features": features,
    }
    (BIN / "strata.BUILD.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"artifact: {out}")
    print(f"manifest: {BIN / 'strata.BUILD.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
