# Helico on Metal (2026-12-09)

Written on the GH200 box, which cannot build Metal (no Apple toolchain; not even `build.sh featurise`, which wants
clang). Everything on branch `helico` is **unbuilt**: the Mac is the first machine to compile and fold it. Do not merge
it into `main`; the CUDA side does that once the log at the bottom says it passed.

## Why

colabfold-cpp's main (f7a6a02, colabfold-cpp#5) carries a new AF3-lineage variant, **Helico** (Open-Athena/helico,
Apache-2.0): Protenix v1 trained without alignments and conditioned on a three-state residue contact map instead.
colabfold-cuda folds it (`cf-af3 --model=helico --contacts=<file>`, colabfold-cuda#7) at stage-by-stage parity with
Helico's own PyTorch modules (every trunk seam, a denoiser call at two noise levels and the confidence head, 1e-7 to
9.6e-7). Its weights are published (af3-any-model 033ef45, `helico/helico.int8.bin.zst`, 232 MB) and the fetcher lists
it - so **the moment this repository takes cpp/ f7a6a02, `--model=helico` downloads and folds on a Mac**, and without
the port changes below it folds WRONG and silently: no contact table, no AdaLN shift, an MSA module that was never
trained, and a template triangle the kernels would refuse or misread. Hence one branch for the pin and the port.

## What changed

- **cpp/ d33930c -> f7a6a02.** The `helico` variant of protenix2 (dialect rows `msaFree`, `ccdIdealConformers`, no MC
  dropout), `--contacts=<file>` -> `batch.contactState` (tokens x tokens: 0 unknown, 1 no contact, 2 contact), the
  walk's twelve added tensors, the refusals (an alignment or a template for helico; `--contacts` for anyone else), and
  every other family's export unchanged (colabfold-cuda's af3 gate, 51 cases, unmoved). Built and gated on Linux by
  colabfold-cuda at this exact commit.
- **af3/pairtrack.mm - the triangle's hidden width** (the one real port change). Protenix v1's template stack runs a
  triangle **128 wide on a 64-channel pair**; every Metal path assumed hidden == pair width. `triHidden(pre, C)` reads H
  off `.projection` (C x 2H; a retired tensor keeps its length) and dies on a malformed one. `triGateWeight` builds the
  gate at C x 4H (`af3_trigate_weight` already took the input width as `rows` and the hidden width as `C`). Where
  H != C, `triangleWide`: LayerNorm at C, `gemmTriGate(..., C = H, in = C)`, planes / contraction / centre norm at H,
  then **unfused**: `linH(cn, outputProjection, v, P, H, C)` and `gemmGatedAdd(xn, gatingLinear, v, pair, P, C, C)` -
  because `gemmGatedAddDual` takes one input width for both its operands. rfd4p's tail is the model. At H == C every
  call is the one it was. `weights.mm`'s parallel fold sizes its weight at 4H.
- **af3/trunk.mm**: the MSA blocks skipped under `trunk.dialect.msaFree`; after `addBoltz2Constraints`, helico's contact
  table added with `addConstraintRows(t.pair, M.f("batch.contactState"), W(E + "helicoContact"), pairs, 0, C, C, 0)` -
  the batch's own copy as the index, NOT through `constraintTableFor` (which keys a cache on a host address a resident
  server's next job can reuse) - and its two refusals.
- **af3/atom.mm** `adaCond` and **af3/diffusion.mm** `transformerWeights`: the AdaLN shift bias
  (`*SingleCondShift`, helico's `norm_s` bias's shift half) added after the atom blocks' shift projection, and copied
  into the token transformer's folded bias row's shift half (zero for every other model).
- The eight diffusion LayerNorm offsets helico's blob carries need nothing: `ln()` already reads `Wopt(offset)` at
  every one.
- **cuda/af3/gate.py** (this repo's copy): colabfold-cuda's two helico cases, `cases()` now identical to colabfold-cuda's;
  **fixtures/5caj-a.contacts** (the crystal's CB pairs within 8 A).

## What to run

```
git fetch && git checkout helico && git submodule update --init cpp
bash build.sh featurise af3
python3 af3/gate.py --only=helico            # fetches 232 MB the first time
python3 af3/gate.py --only=helico --write    # ...then record this chip's baseline
python3 af3/gate.py                          # every other case must be unmoved against this chip's baseline
```

The gate's two cases test different things: `helico-6mrr` folds a designed protein from its sequence alone (the trunk,
the template stack's wide triangle, the diffusion with its shift bias); `helico-5caj-contacts` folds a NATURAL protein
with a contact list, which is **pLDDT 27 without the list and 91 with it** - so a build that drops or misreads the
contact table cannot pass it. If `helico-5caj-contacts` reads pLDDT ~27, the table is not reaching z_init.

## What the GH200 measured (the reference, not the bar)

| case | GH200 (CUDA) |
|---|---|
| af3/gate.py `helico-6mrr` | 1.109 A, pLDDT 83.87, pTM 0.7437 |
| af3/gate.py `helico-5caj-contacts` | 1.390 A, pLDDT 90.67, pTM 0.9313 |
| the same, no contacts (not a gate case) | pLDDT 27.40, pTM 0.1700 |

A fold does not reproduce to the digit across GPUs; a Mac number near these is a pass.

## Worth watching

- **The wide triangle is new code on paths never run together.** `gemmTriGate` with `in != C` has only been used by
  rfd4p, with SEPARATE a / b planes; AF3 passes interleaved planes (`a`, `a + plane`, channel stride `2 * plane`). The
  kernel reads only `tgPairs` / `tgC` for the layout, so it should hold - but if the template stack misbehaves, that
  pairing is the first suspect, then the quartered weight at H (`triQuartersApply(128)`) and `gemmGatedAdd` at C = 64.
  The template stack is in both gate cases, so a wrong triangle shows in both.
- **A compile error in `pairtrack.mm`** is the likeliest first failure: `triangleWide` is a template defined before
  `triangleT` and uses `sharedNorm`, `pairLn`, `bigBuffer`, `triPlanes`, `triContract`, `linH`, `gemmGatedAdd` - all
  declared above it or in core.h / af3.h, but unchecked by a compiler.
- **A resident server**: the gate's `served` arm folds helico's cases again on one server; the contact map is read from
  each job's own batch, so it must hold to 0.000 A as on CUDA.

## Log

(the Mac's first build goes here: the build, `--only=helico` and its `--write`, the full gate)
