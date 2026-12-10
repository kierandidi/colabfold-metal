# Branch `review-fixes`: the 2026-12-09 review's fixes, written for Metal (2026-12-10)

This branch ports to Metal the inference-side fixes from the review of colabfold-cuda and colabfold-cpp. It covers
`dev/CUDA-FIXES-2026-12-09.md` items 0-15 and the cpp bump that `dev/CPP-3CE665C.md` asks for. The colabfold-cuda
reference is `b3b5187`, which pins cpp at `f7a6a02`.

**Nothing here has been compiled or run.** All of it was written on the Linux A100 box, which cannot build Metal. Only
two kinds of check were made:

- `g++ -std=c++17 -fsyntax-only` on `core/model.cpp` (with `_Float16` shimmed) and on `scores.cuh` through
  `af3/output.mm`'s shim;
- `rfd4p/derive.sh` against the new cpp, which still derives all three headers.

The `.mm` and `.metal` files were checked by reading only. Build first, then gate, and merge to `main` only if the
gates pass. Do not push to `main` without the user.

## 1. Build

```
git submodule update --init          # cpp/ is now at f7a6a02
bash build.sh featurise af3 af2 ef2 bioemu2 rfd4p
```

Where a build error is most likely:

- `af3/af3.metal`, `af3_chiral_grad`: uses `rint` and a hoisted `mid`.
- `af3/confidence.mm`: the pLDDT head's `hd` and the two lambdas `reduceOver`/`reduce`.
- `rfd4p/main.mm`: new includes `<sys/file.h>` and `<fcntl.h>`, and `flock`.
- `core/model.cpp`: `blobSources` now takes a convention out-parameter.

## 2. Gates

Run every port's `gate.py`: `af3`, `af2`, `ef2`, `bioemu2`, `rfd4p`. `af2`, `ef2` and `rfd4p` have a `served` arm.
`af3/gate.py` has none, so check item 0 by hand:

1. Start `cf-af3 ... --serve` with Boltz-2.
2. Fold two jobs of the same length with different contacts.
3. Fold the first job again.
4. Each fold must match the same job folded cold.

### Baselines expected to move

Re-record a baseline only for a move that one of these explains:

| What | Why | Size of the move |
|---|---|---|
| Chai-1 ipTM and ranking_score (complexes) | `2ac4bfa`: chai-lab's d0 | ipTM falls, a lot for an ion or a small partner (CUDA: 0.69 -> 0.04); no coordinates |
| Chai-1 PAE | `4549f0c`: only if the pinned blob is stamped convention 3 or later | up to 0.3 A on CUDA; if it moves, the old value was the crossed one |
| every RF3 fold | `977d780`: the chirality gradient | slightly |
| RF3 chain_ptm / chain_pair_iptm with a ligand bond | `ae87561`: outputAsymId | e.g. 0.47 -> 0.61 |
| af3-lineage folds with > 128 MSA rows | `c531443`: OPM scaling | rounding (see risks) |
| OpenDDE contact_probs | `19466fe` | fewer pairs above 0.5; no coordinates |
| chain_pair_pae_min with an ion | `39776b4` | that row becomes null |
| AF2 with an X | `ae752ab` | X is UNK with no atoms; other AF2 cases unchanged |
| af3 kitchen-sink and glycan | cpp 8d873e0 (CCD ideal coordinates centred), via the bump | as CUDA's e401c16 re-recorded |
| rfd4p groups-5o45, oracle-groups, order, crdgroups | cpp #8 index groups and partial diffusion, via the bump | as CUDA's e401c16 |
| bioemu2 propagation step1 | cpp: `--propagate-from` now defaults to equilibrium mode (CUDA c253e15) | on CUDA, 0.27 -> 0.68 A |
| Boltz-2 with a modified residue over 24 atoms | `47a9e97`: wide tokens | the residue gains its atoms |

Everything else should hold its baseline. Seeds below 2^32 are untouched by `df37f4a`.

## 3. Every change, with its risk

| Commit | Change | CUDA / cpp | Risk |
|---|---|---|---|
| `ce14a90` | cpp -> f7a6a02; af3 refuses `--model=helico` / `--family=helico` | cpp #6-#8, Helico | low: API changes are defaulted |
| `47a9e97` | `WIDE_TOKENS`; the pLDDT head runs over 24 slots and is spread over a wider token | dba764d | **medium**: assumes every kernel sized by `batch.dense` takes dense > 24 (no literal 24 remains in af3/, but a fixed-size threadgroup array would not show up in a grep). Test a Boltz-2 GTP 5' cap |
| `4549f0c` | blob reader reads `__meta__/__convention__`; `bundleShapes(..., forWalk)` | a661091, 156cde6 | low-medium: a malformed record now dies |
| `ecfa230` | `Model::inputGeneration()` keys the constraint tables and RF3's chirality index | ac2b24b | low |
| `df37f4a` | trunk seed from the low 32 bits | 7ca5a32 | low |
| `c59e8c8` | protenix's native draw capped below `--max-msa` 1024 | f0d1262 | low |
| `2ac4bfa` | Chai-1 ipTM at d0 of the other chains | cf01221 | low |
| `ae752ab` | AF2 X = type 20 (target_feat, side chains, writers) | 7a005b5 | low-medium: relies on the bundle's 21-row geometry tables, as CUDA does |
| `c531443` | OPM half-sum shift above 128 rows (`ceil(log2(S/32))`) | 419f717 | **high**. CUDA scales the f32 accumulator; Metal scales the half LEFT OPERAND. The shift grows to 8-9 at 8,076-16,384 rows, which can push small values into subnormals. Compare Boltz-2 and protenix2 on a deep alignment against the old baseline. If they move by more than rounding, carry the scale as the product GEMM's alpha instead |
| `be264da` | ef2 pLDDT: barrier before the sums overwrite the maximum | class of 52011d3 | low |
| `8655270` | rfd4p: NaN latents -> inverse goes ahead from zero latents, partial diffusion dies | ffe58a5 | low |
| `63b14dc` | rfd4p metrics/refold: C_CRD + centerShift | 15055f6 | low |
| `ae87561` | chain-level scores read `batch.outputAsymId` | d58f7b9 | low |
| `39776b4` | chain_pair_pae_min skips frameless rows | c94b68a | low |
| `24b8583` | rfd4p `--job` work directory locked; the next run takes `<job>.2.featurised` | 25084f6 | low-medium: flock on macOS, untested |
| `1c56762` | rfd4p metrics/refold writes checked; numbering ignores a dot in a directory | cdb939f | low. Metal keeps its own `_1.._N` scheme for structures |
| `19466fe` | OpenDDE contact cut on 2.25-25.75 A | 6c99cc1 | low |
| `977d780` | RF3 chirality gradient: 2 (angle - ideal) * short-way dAngle | 5b0f078 | medium: a new formula in a shader; check an RF3 fold's bonds and that `rint` compiles |
| `7e1f364` | README `git clone --recursive` | 2ee09cf | none |

### Not done, and why

- **Helico**: refused by name, not ported. Its contact table, adaptive LayerNorm shift and MSA-free trunk are
  colabfold-cuda's alone.
- **CUDA `8d4a210`** (BioEmu2's memory estimate) and the T4/Hopper/V100 build commits: CUDA's own allocator and
  architectures.
- **`--relax` refusal of X** (in 7a005b5): Metal's af2 has no `--relax`.
- **Metal's bioemu2 README**: not updated for `--propagate-from` defaulting to equilibrium (CUDA c253e15 changed only
  its README and baseline; the behaviour comes with the featuriser).
