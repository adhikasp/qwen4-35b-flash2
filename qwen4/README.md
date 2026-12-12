# qwen4 overlay

Our part of the single tree in this repo. The engine and the server stay as
close to upstream as possible; everything ours lives here.

```
src/                          the one source repo, origin = zgsndzq/qwen4-35b-flash2
  engine/                     upstream engine tree (Niko1221/Strata main)
  terminal/                   server + CLI, upstream tree with our edits
  qwen4/                      this directory
    README.md                 this file
    VENDOR.md                 base commit, upstream rules, what is ours
    features.ini              build / patch switches
    patches/                  only real source patches, if any
    tools/
      features.py             INI reader (env vars + argv)
      check_features.py       every key must still have a reader
      build_qwen4.py          features.ini -> CMake -> artifact
  llmserver.json llmserver.bat
```

Upstreams are remotes, not second checkouts: `origin` is ours,
`upstream-niko` is `Niko1221/Strata` (engine baseline), `upstream` is
`saatvik-viniak/Strata` (the server-side history we came from).

## Build

```bat
cd E:\qwen4\src
python qwen4\tools\check_features.py --verbose
python qwen4\tools\build_qwen4.py
```

The CUDA architecture defaults to the sm_89 the fork was written for
(`QWEN4_BUILD_CUDA_ARCHS` in `features.ini`). Any other card needs it named:

```bat
python qwen4\tools\build_qwen4.py --arch 86 --ptx              :: RTX 3060 Ti / 3070 / 3080 / 3090
python qwen4\tools\build_qwen4.py --arch "86 89" --ptx         :: one binary, Ampere + Ada
```

Without a flag for the host card the engine loads the pack and then dies with
`no kernel image is available for execution on the device`; `--ptx` is what
lets a newer card JIT. See `VENDOR.md` for the full recipe and the check.

Results go to one place, always the same names:

```
bin/strata.exe          the engine
bin/strata.BUILD.json   engine commit, branch, build time, every switch
```

The DLLs the loader needs (cublas, cublasLt, cudart, MSVC runtime) are staged
beside it, so `bin/` is a runnable directory on its own. `llmserver.json`,
`scripts/build_runtime.py` and `llmserver.bat` all point at `bin/strata.exe`:
no hash in the file name, nothing to re-point after a rebuild. The commit is
in the manifest, which is where a build id belongs.

By default it builds `engine/` in this repo. `--fork D:/path/to/Strata` (or
`QWEN4_FORK`) points it at another checkout.

## Update upstream

1. `git fetch upstream-niko`
2. Engine only: `git checkout upstream-niko/main -- engine/`
   Whole tree: `git merge upstream-niko/main` (conflicts in `terminal/` stay ours,
   `engine/` takes upstream).
3. `python qwen4\tools\check_features.py --verbose` must report 0 dead switches.
4. Build, compare 3K / 45K / 128K against `bin/strata-golden-0.1.75.2-avx.exe`.
5. Only after the comparison passes, keep the new `bin/strata.exe`.

Launch numbers are not here: they live in `llmserver.json`.
