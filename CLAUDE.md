# Working on colabfold-metal

The native Metal ports, split out of LocalFold (2026-11-10) with their history. The development material is in
`dev/`: [`dev/README.md`](dev/README.md) indexes it and says how to run the gates, and [`dev/METAL.md`](dev/METAL.md)
is the full record (the layout, the gates' numbers, speed, memory, and the traps that each cost time). The README is
for users. This file is how to work here.

Built and gated on an M2 since the split (2026-11-10/11, and again in the 2026-11-15 cleanup that matched
colabfold-cuda's: no environment variables, every setting a flag).

## The rules of this repository

- **One binary a model, at the top:** `bash build.sh featurise af3 af2 ef2 ...` writes `./cf-af3`, `./cf-af2`,
  `./cf-ef2`, `./cf-bioemu2`, `./cf-rfd4p`, `./cf-bench`, `./cf-selftest`. A folder holds a port's source.
- **No JavaScript; Python only for gates and tools.** The JavaScript a port is compared against is LocalFold's.
- **`cpp/` is sokrypton/colabfold-cpp (public), a git SUBMODULE here and in colabfold-cuda** - the featurisers, the
  weight fetcher, the host headers; one copy (a subtree on 2026-12-04, a submodule since). Clone with `--recursive`, or
  `git submodule update --init`; `build.sh` refuses an empty `cpp/`. To change it: commit INSIDE `cpp/` (a branch, not
  the detached HEAD), `dev/check_cpp.sh push`, commit the pin here, then `dev/check_cpp.sh pull` and commit the pin in
  colabfold-cuda. `dev/check_cpp.sh` alone fails unless `cpp/` is checked out at the pinned commit, clean, and that commit is
  colabfold-cpp's main - run it before pushing. A Colab tarball is `git ls-files --recurse-submodules | tar -cf - -T -`.
- **Still shared with colabfold-cuda by hand, at the same paths:** `af2/gate.py` (its header differs here), `ef2/gate.py`,
  `rfd4p/gate.py`, `af3/score.py`, `af3/bonds.py`, `served.py` and `gate_baseline.py`. A change to any of them is made in
  both repositories (`diff` them before committing).
  `cuda/af3/` is colabfold-cuda's AF3 gate, which `af3/gate.py` here takes its cases and the A100's baseline from.
- **Weights:** `~/.cache/localfold`, or `--weights-dir`, for every binary and both backends.
- **A change is gated here, then LocalFold bumps its `metal/` pin.**

## Gates

```
python3 af3/gate.py       # colabfold-cuda's AF3 cases and two of Chai-1's, this chip's baseline, the A100's beside it
python3 af2/gate.py       # the same file as colabfold-cuda's: on a Mac it folds ./cf-af2 against this chip's baseline
python3 ef2/gate.py
python3 rfd4p/gate.py     # the same file as colabfold-cuda's; no Mac baseline yet: its first run is NEW, --write records it
python3 bioemu2/gate.py   # colabfold-cuda's folds and served arms (not its oracle arm: hand-made dumps), this chip's baseline
python3 bench/gate.py     # the GEMM's speed, this chip's own times
```

🔴 **`af3/gate.py`'s nine `af3-*` cases fold the website's int5 bundle, `model-af3-int5/` in this checkout** - link
LocalFold's (no DeepMind terms are involved), or they fail "holds no *.bin.zst". The A100's figures beside them are
colabfold-cuda's `--model=af3`, the af3-any-model blob, so they are not the same weights: the kitchen sink reads 68-73
here over six seeds against the A100's 83.1, and 80.1 / 80.5 through the blob on an M5 (2026-12-09). The int5 bundle
costs that job ~10 pLDDT since colabfold-cpp 19a41a1's conformer augmentation (before it, int5 read 74.9 here and the
blob 69.5 there) - a property of the bundle, which the page folds too, not of this port.

A baseline is one chip's (`<port>/gate-baseline.<chip>.json`, gate_baseline.py); one with none of its own is held
to its generation's, else the M2's. `--write` re-records after a deliberate change - only then.
`--only=` runs part of a gate and `--tmp=<dir>` moves its folds; [`dev/README.md`](dev/README.md) has the rest,
including the bench gate's per-chip speed baselines.
