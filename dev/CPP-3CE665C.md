# Handoff: bring Metal up to colabfold-cpp 3ce665c and colabfold-cuda e401c16 (2026-12-09, late)

Branch `handoff`. It is written on the A100 box, which has no Mac, so nothing here has been built. Build it, make the
changes in section 2, gate, and merge to `main` only if the gates pass. Do not push to `main` without the user.

## What happened since 2c7a40c

Nine bug-fix PRs from ashanehsazzadeh-dev landed on 2026-12-09, after an independent review of every commit against
each model's own released code, with review fixes on top:

- colabfold-cpp #6, #7, #8 → colabfold-cpp `main` 3ce665c;
- colabfold-cuda #8–#13 → colabfold-cuda `main` e401c16, which pins `cpp` at 3ce665c.

colabfold-cuda e401c16 is the reference for every change below. All of its gates pass on an A100 and a GH200.

## 1. Move `cpp` to 3ce665c

Most of what it brings reaches Metal through `model.bin`, with no code needed:

- alignment, template and flag fixes (#6);
- ligand, modified-residue and SMILES-conformer fixes, with OpenDDE's OXT repair done as OpenDDE does it (#7);
- RFD4 conditions and index groups (#8);
- CCD ideal coordinates centred (8d873e0).

The output writers in `structure.h` also changed (#7: `_struct_conn`, author numbering), so expect build errors where
Metal calls them, as last time.

## 2. Changes Metal needs in its own code

**2a. Chai-1's convention record: do this with the `cpp` move, or Metal Chai-1 breaks.**

- **Why:** the new `cpp/featurise/af3_weights.h:369` treats a Chai-1 blob as having its confidence head's
  single→pair halves **crossed** unless the weight walk sees `__meta__/__convention__`. The pinned blob is stamped
  convention 3 and stored straight.
- **What breaks:** a loader that drops the record makes the walk "uncross" correct weights. In CUDA that moved PAE by
  up to 0.3 Å.
- **Mirror:**
  - colabfold-cuda **a661091**: `blobRecords(shards, forWalk)` names `__meta__/__convention__` to the walk when the
    record is ≥ 3;
  - **156cde6**: read that record by its dtype (one int32, anything else refused).
- **Test:** the same weights stored with no record, at convention 2 and at convention 3, give identical PAE.

**2b. Chai-1's confidence head reading stale f16 weights: colabfold-cuda 8bbb846.**

- **The bug:** `foldDualOutputs` adds each triangle attention's second output projection into the f32 weight, but the
  default path read an f16 copy made before the sum. PAE came out too low, and pLDDT and ipTM too high.
- **The fix:** refresh the f16 copy after summing.
- **Effect in CUDA:** PAE went from 0.26–1.25 Å off chai-lab 0.6.1's to 0.02–0.11 Å.
- **For Metal:** if it has the same f16 copy, it has the same bug.

**2c. Other port-side fixes to check for a Metal twin.** These are from colabfold-cuda 153bbfe..e401c16; the full list
is `git log --no-merges 153bbfe..e401c16 -- af3/src af2/src ef2/src bioemu2/src rfd4p/src`. The ones most likely to
apply:

- **Chai-1:**
  - **cf01221**: ipTM as chai-lab computes it;
  - **d5fea81**: ESM2's third rotary frequency;
  - **f6a40e3**: apply `--motif`;
  - **92de012**: pair-track scratch given back between MSA blocks.
- **AF3 lineage:**
  - **ac2b24b**: constraint tables and Chai-1's id ranks rebuilt for each job (served mode);
  - **c94b68a**: tokens with no frame left out of `chain_pair_pae_min`;
  - **1741bed**: save the best seed's embeddings and distogram, not the last's;
  - **7ca5a32**: the trunk seeded from the low 32 bits;
  - **1bf9926**: the unfused transition's product kept off its input;
  - **419f717**: the outer product mean's f16 sum scaled at ≤ 1,024 rows too;
  - **6c99cc1**: OpenDDE contact probabilities cut at 8 Å.
- **Model-specific:**
  - **dba764d**: Boltz-2 keeps a modified residue's atoms past the 24th;
  - **22cf91e**: Boltz-2 sizes its memory check by the alignment's real depth;
  - **fc4f4be**, **2eef2f8**, **d58f7b9**, **5b0f078**: RF3's `--motif` atom names, chirality index and gradient,
    and chain-score d0;
  - **f0d1262**: Mol-1 and Protenix-2 honour `--max-msa` below 1024.
- **AF2:** **7a005b5** (X is its own residue type), **bc4a90f** (the outer product's normaliser).
- **ESMFold2:** **caca2f1** (the denoiser's scratch).
- **RFD4:**
  - **3cb53d5**: coordinate-group labels permuted at every step, which pairs with cpp #8;
  - **d8fa46e**: partial diffusion starts from the input;
  - **572860e**: chirality refit on every token;
  - **15055f6**: C_CRD in the design's frame;
  - **ffe58a5**, **cdb939f**, **25084f6**: output-file handling.

CUDA-only items need nothing on Metal: FP8, Hopper/B200 kernels, CUDA versions, `--gpus`, and driver 535.

## 3. Gates, and the moves to expect

The A100 and GH200 saw these moves, each traced to a cause before its baseline was re-recorded:

- **AF3 kitchen sink and glycan:** both come from **8d873e0** (ideal coordinates centred). This was found by
  bisecting the featuriser across the merged PRs; nothing else touches those jobs' AF3 inputs. On the Mac these two
  `af3-*` cases need AlphaFold 3's terms, so they may not run there.
- **RFD4 `groups-5o45`, `oracle-groups`, `order`, `crdgroups`:** cpp #8 and cuda #9, as their author predicted.
- **Chai-1 confidences:** expect them to move with 2a and 2b. Coordinates should not.

Re-record a moved baseline only after confirming its cause on the Mac (before/after builds on that case), and say so in
the commit. Run the Chai-1 two-template 1BRS fold again: pLDDT and ipTM may drop slightly with 2b, which is the fix
working.

When the gates pass, merge to `main`. LocalFold's `metal` pointer stays at 2c7a40c until its JavaScript featuriser is
brought up to the same `cpp`; the user decides that.

## Commit identity

Commit as `sokrypton <so3@mit.edu>` with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
