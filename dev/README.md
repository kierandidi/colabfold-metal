# Developing colabfold-metal

The README is for someone folding a protein. This directory is for someone changing the ports: the record of what
was measured, how to check a change, and the notes left between machines. `CLAUDE.md` at the top is the short
version for an agent working here.

## The notes

| File | What is in it |
|---|---|
| [`METAL.md`](METAL.md) | The full record: the layout, the website through `localfold serve`, the gates and their numbers, how fast, memory, the traps that each cost time, what is next, and whether every capability is ported |
| [`DEEP-MSA.md`](DEEP-MSA.md) | The handoff for the row-blocked MSA path (Protenix-2, Mol-1 and Chai-1 reading past 1,024 rows), the fit check that counts those rows, and `die()` ending a served job: written on the A100 box, then built and checked on an M2 (2026-12-08: its log) - what was compared and measured, with CUDA's numbers |
| [`OPENDDE-V2.md`](OPENDDE-V2.md) | The handoff for OpenDDE-v2 (cpp/ to 0356327, the move CUDA made with no port-code change) and ESMFold2.1 fetched as int8, on branch `opendde-v2`: unbuilt on the A100 box - what changed, what to run on a Mac, the A100's numbers, and a log for the result |
| [`HELICO.md`](HELICO.md) | The handoff for Helico (cpp/ to f7a6a02; the template triangle's hidden width, the contact table, the AdaLN shift bias, no MSA module), on branch `helico`: unbuilt on the GH200 box - what changed, what to run on a Mac, CUDA's numbers, what to watch, and a log for the result |
| [`EF2-BLOBS.md`](EF2-BLOBS.md) | The handoff for reading biohub's released ESMFold2 and ESMFold2-Fast straight from af3-any-model's blobs (`--model=ef2`, `--model=ef2-fast`): what changed and how to check it on a Mac |
| [`../fixtures/af3-jobs/README.md`](../fixtures/af3-jobs/README.md) | Where AlphaFold 3's own example jobs, which the AF3 gate folds, come from |

## The layout

| Folder | What is in it |
|---|---|
| `af3/`, `af2/`, `ef2/`, `bioemu2/`, `rfd4p/` | One port each, flat: its kernels, its stages, `main.mm`, its gate (`gate.py`) and its baselines |
| `core/` | What every port is written against: the device, memory, the GEMM and flash attention on Apple's 8 x 8 matrix units, the weight decoders |
| `cpp/` | The featurisers (a job JSON in, each port's input out), the weight fetcher, and host C++ shared with colabfold-cuda |
| `bench/`, `selftest/` | `./cf-bench` (the GEMM speed gate's benchmark) and `./cf-selftest` (the core against host references) |
| `cuda/` | colabfold-cuda's AF3 gate, which `af3/gate.py` takes its cases and the A100's baseline from |

`bash build.sh <names>` builds `./cf-<name>` at the top of the checkout; `bash build.sh bench selftest` builds the
two tools.

## Running the gates

The gates fold colabfold-cuda's own cases, score them against the crystal structures in `fixtures/`, and hold each
to this Mac's own baseline. The A100's result is printed beside every case.

```
python3 af3/gate.py       # nine models, a ligand and a phosphoserine, DNA, templates, a glycan; two of Chai-1's cases
python3 af2/gate.py       # the same file as colabfold-cuda's: on a Mac it folds ./cf-af2
python3 ef2/gate.py
python3 rfd4p/gate.py     # forty RFD4-Proteina jobs from the published int8 bundle (the same file as colabfold-cuda's)
python3 bench/gate.py     # the GEMM's speed, this chip's own times
```

- **`--only=<case or model>[,...]`** runs part of a gate (`python3 af3/gate.py --only=boltz2,af3-6mrr`,
  `python3 af2/gate.py --only=folds`).
- **`--tmp=<dir>`** puts a gate's folds somewhere other than the default temporary directory.
- **`--write`** records this chip's baseline. Do it only after a deliberate change, never to make a red gate green.

**A baseline is one chip's.** The answer gates read `<port>/gate-baseline.<chip>.json` (`gate_baseline.py`) and
hold each case to 0.05 A and 0.5 pLDDT. A chip with no baseline of its own is held to its generation's (an M5 Pro
to the M5's), else the M2's. A gate with no baseline at all reports its cases as NEW, and `--write` records them.

**Speed is never shared between chips.** The answer gates cannot see a kernel slow down, so `bench/gate.py` times
the bench's plain and extended-epilogue arms against `bench/bench-baseline.<chip>-<cores>c.json` and fails at 1.3x.
A new chip records its own. A change to `core/gemm.metal` wants that gate run on an M1 or M2 (static registers) as
well as on the chip that wrote it.

## Shared with colabfold-cuda and LocalFold

- **`cpp/` is colabfold-cuda's, byte for byte, at the same path**, and so are `af2/gate.py`, `ef2/gate.py`,
  `rfd4p/gate.py`, `af3/score.py`, `af3/bonds.py`, `served.py` and `gate_baseline.py`. A change to any of them is
  made in both repositories: `diff` the two trees before committing. Comments in those files that cite `docs/...`
  name colabfold-cuda's or LocalFold's documents, not this repository's.
- **The JavaScript references stay in LocalFold.** LocalFold's JavaScript featuriser is the reference the native
  featurisers are held to, so this repository has no JavaScript. Many comments here cite LocalFold's `docs/`
  (`docs/AF3.md`, `docs/BIOEMU2.md`, ...); those are LocalFold's files.
- **A change is gated here, then LocalFold bumps its `metal/` submodule pin.**
