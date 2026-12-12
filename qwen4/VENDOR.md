# qwen4 vendor record

- Upstream: `Niko1221/Strata`
- Base commit: `3c18849d` (main, 2026-12-08)
- Engine version: `0.1.75.2`
- Local branch: `main` (this repo); engine arrives via `upstream-niko`, not a fork branch
- Golden fallback: `E:/qwen4/src/bin/strata-golden-0.1.75.2-avx.exe`
  (known good: 76.6 tok/s at 32K, fp16 KV, DFlash2)

## What we take from side branches

**Nothing right now.** Niko main already carries the equivalent code:

- The `far` local and the KV-lend block from alesha PR #20 do not exist on this
  base; only its `/STACK:33554432` is useful, and `build_qwen4.py` sets that
  itself (`QWEN4_BUILD_STACK_MB`).
- Niko main already has the DFlash2 `--prefill-head-alias` path and a stricter
  head guard than alesha PR #18, so there is no patch to apply.

`#19` (IQ4XS fused down) waits until we switch to UD-IQ4_XS.
`#21` (split taps) is not used: one GPU.

### Architectures, not one card

The 0.1.75.9 Windows package the model card points at is sm_89 only, with no
PTX (`engine/BUILD.json`: `"archs": [89], "ptx": false`). On any other card
the engine starts, loads the pack, and then dies with

    kv_stream: reset: no kernel image is available for execution on the device

the moment a CUDA kernel is launched. The geometry is *not* the problem: the
engine is compiled for `q4_lite` (hidden 2048, 40 layers, expert ff 512) and
that is the shape of the published IQ3_XXS pack. Only the machine code was
missing.

Two switches, both with readers in `tools/build_qwen4.py`, and a flag each:

| switch | default | effect (`--arch`, `--ptx` override for one build) |
| --- | --- | --- |
| `QWEN4_BUILD_CUDA_ARCHS` | `89` | numbers, comma or space separated; each becomes `<n>-real` |
| `QWEN4_BUILD_PTX` | `0` | `1` adds `compute_<last>`, so a newer card JITs |

```bat
:: Ampere desktop (RTX 3060 Ti / 3070 / 3080 / 3090), sm_86 machine code + PTX
python qwen4\tools\build_qwen4.py --arch 86 --ptx --build-dir F:\build-sm86

:: one binary for Ada and Ampere
python qwen4\tools\build_qwen4.py --arch "86 89" --ptx
```

`bin/strata.exe` is overwritten either way; keep the Ada build if that is the
host card, or pass `--build-dir` and copy the exe out. Verify before trusting it:

```bat
cuobjdump --list-elf bin\strata.exe | findstr /c:"sm_86" /c:"sm_89"
bin\strata.exe --geometry        :: must print q4_lite
bin\strata.exe --version         :: must print the CUDA toolkit it was built with
```

The toolchain paths now fall back from the vendored `QWEN4_TOOLS` tree to the
usual `C:\Program Files` installs (`ProgramFiles(x86)\Microsoft Visual
Studio\2022\BuildTools`, `Windows Kits\10`, `NVIDIA GPU Computing Toolkit\CUDA\v<n>`,
`CMake\bin`), and the CUDA runtime DLLs are staged from `bin\` (CUDA 12) or
`bin\x64\` (CUDA 13) with the major version read from the toolkit. A machine
without the vendored tree needs nothing but nvcc, CMake, Ninja and MSVC.

The patch switches stay in `features.ini` at `0` so `check_features.py` keeps
tracking them; flip one to `1` only when a patch is actually applied.

## Build

```bat
cd E:\qwen4\run
python qwen4\tools\check_features.py --verbose
python qwen4\tools\build_qwen4.py
```

The build script sets the MSVC/SDK/CUDA environment itself. It writes
`bin/strata.exe` and `bin/strata.BUILD.json`, and stages the runtime DLLs
beside them.

## Update rule

1. `git fetch upstream-niko && git log --oneline main..upstream-niko/main`
2. Only follow `engine/src/program/generate.cpp`, `engine/src/prefill/*`,
   `engine/src/kernels/cuda/*`, `engine/CMakeLists.txt`.
3. `git checkout upstream-niko/main -- engine/` (engine only), or merge the
   whole tree and keep `terminal/` ours.
4. Run `check_features.py --verbose`; every switch must still have a reader.
5. Build, then compare 3K / 45K / 128K prefill and decode against the golden
   binary. Do not overwrite the golden binary.

## Launch numbers

They do not live here. `llmserver.json` is the only profile: the PolyStrata
no-draft fallback and its binary were retired with the tree cleanup.
