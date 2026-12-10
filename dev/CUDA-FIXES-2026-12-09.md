# The CUDA ports' 2026-12-09 fixes that Metal still needs

An audit of colabfold-metal main `2c7a40c` against the inference-side fixes that landed in colabfold-cuda by
`b3b5187` (cpp `f7a6a02`). It was done by reading code on the A100 box, which cannot build or run Metal: every item
below is a reading to confirm, then a fix to make and gate on a Mac. Read each CUDA commit with
`git show <hash>` in a colabfold-cuda checkout; the message says what was wrong, what the genuine reference does and
how it was tested.

## First: the cpp bump

Metal's `cpp` is at `d33930c`; CUDA's is at `f7a6a02`, 110 commits later. Every featuriser fix (Boltz-2's RDKit
aromatic bonds, OpenDDE's stray OXT, RF3's alignment rows, the free amino-acid ligands, the SMILES fixes, Helico) arrives
with that bump and needs nothing of Metal but the port-side changes it implies. `dev/CPP-3CE665C.md` covers the
3ce665c part (the Chai-1 convention record, the f16 refresh); the later commits add these port-side needs:

- **Boltz-2 tokens wider than 24 atoms** (CUDA `dba764d`, cpp `b7ceb58`): the featuriser's `--wide-tokens` widens a
  modified residue's token. cf-af3 passes it for Boltz-2 itself; Metal must too, and everything sized by `batch.dense`
  (`af3/confidence.mm`'s pLDDT head among them) must take a width past 24. Until it does, keep 24 - the featuriser
  only widens when asked.
- **`msaNativeRows`** (CUDA `f0d1262`): the cap argument the item below reads.
- **`batch.outputAsymId`** (CUDA `d58f7b9`): RF3's chain-level d0, item 9.

## Metal's own code, by what a user would notice

0. **A served or batched job can fold with the previous job's constraints** (CUDA `ac2b24b`; the review's top-ten fix 3).
   `af3/constraint_tables.h:20-24` keeps each site's table keyed on `M.hostF(batchKey)`, the input's host address -
   which the next job of the same size can get back after `unloadInput`. RF3's chirality index is keyed the same way
   (`af3/atom.mm:354`, `CHIRAL.input == M.i("chiral.centers")`). CUDA keys both on the input's segment, which is never
   reused; or forget them at the start of every job. CUDA's test: six Boltz-2 jobs with different contacts each match
   the same job folded alone, in a batch and on a server. Add such a case to the served arm.
1. **The trunk's seed takes all 64 bits** (CUDA `7ca5a32`). `af3/main.mm:238` sets `t.drawSeed = seedGroups[gi][0]`,
   while `sampleSeed` (`main.mm:25`) puts the sample index in the high word - so the README's way of rerunning sample
   k alone (seed s + k·2^32) draws different alignment rows and does not reproduce it. Seed the trunk from the low 32
   bits. CUDA's test: the 5CAJ OpenBind-0 rerun's trunk matched after (3.3% apart before), atoms 0.03 Å (0.36).
2. **`--max-msa` below 1024 does nothing for Mol-1 and Protenix-2** (CUDA `f0d1262`). `af3/trunk.mm:45`:
   `if (t.native) { t.S = t.P; ... }` draws from the whole pool whatever the cap. Below 1024 the cap must bound the
   rows a pass reads, as it does for Chai-1. Needs the cpp bump's `msaNativeRows`.
3. **Chai-1's ipTM is AlphaFold 3's** (CUDA `cf01221`). `af3/confidence.mm:225-252` takes one d0 over all tokens.
   chai-lab takes ipTM's d0 from the tokens outside the anchor's chain; CUDA's iptm and ranking_score fell to
   chai-lab's (a protein with one ion 0.69 -> 0.04, a 12-base duplex 0.46 -> 0.07). Chain-level scores keep AF3's
   definition. The shared half is `ptm.h` in the cpp bump.
4. **AF2 folds X as valine** (CUDA `7a005b5`). `af2/af2.metal:9` clamps the restype to 0..19 for target_feat, and
   `:856` likewise for side chains; `af2/main.mm:96,239,349` carry the same "X as V". AlphaFold 2 and ColabFold give X
   its own embedding (20) and no side-chain atoms. CUDA also leaves X out of an mmCIF's sequence and keeps
   auth_seq_id, and `--relax` refuses an X by name.
5. **OpenBind-0's outer product mean can overflow f16 at 1,024 rows** (CUDA `419f717`). `af3/trunk.mm:399` scales the
   sum only above 1,024 rows; CUDA now scales whenever the sum is held in f16 (above 128 rows). OpenBind-0's last MSA
   block gave NaN at the default 1,024. Other folds over 128 rows move by rounding.
6. **A race in ef2's per-atom pLDDT** (the class of CUDA `52011d3`, a different kernel). `ef2/ef2.metal`
   `ef2_plddt_atom`, the `bins <= 64` branch (~1350): 64 threads, two simdgroups; both read `red[0]`, `red[1]` for the
   maximum after the first barrier, then simdgroup 0 writes `red[0] = w` with no barrier between - so simdgroup 1 can
   read the sum as the maximum. Add a `threadgroup_barrier` before the second write (or use `red[4..7]`).
7. **rfd4p, unresolved input atoms** (CUDA `ffe58a5`). The encoder masks as CUDA's did (`rfd4p/encoder.mm:58-72`)
   and nothing checks the latents (`sampler.mm:440-455`): one unresolved atom makes every latent NaN and the run
   writes an empty design and exits 0. CUDA: inverse folding goes ahead if the CAs are present, partial diffusion
   stops with a message.
8. **rfd4p, `--refold` with a C_CRD target** (CUDA `15055f6`). `rfd4p/metrics.mm:59` hands the centred
   `condCoord` to `coordsWithInsertion`/`refoldDesign` (`:101-103`) while the design was moved back by `centerShift`
   (`output.mm:169-171`): the AF2 template's side chains sit away from its backbone. Put both in one frame.
9. **RF3's chain-level d0** (CUDA `d58f7b9`): `af3/confidence.mm:221` reads `batch.asymId`; use
   `batch.outputAsymId` (after the bump) so a ligand-bonded residue counts in its written chain.
10. **rfd4p, two runs of one job** (CUDA `25084f6`): `rfd4p/main.mm:666` always uses `<job>.featurised`, unlocked. CUDA
    locks it and gives the next run `<job>.2.featurised`; an explicit `--work-dir` is used as given.
11. **rfd4p's other writes** (CUDA `cdb939f`; Metal's `2c7a40c` already covers the structure). `--metrics`
    (`metrics.mm:80`) and `.refold.json` (`:105`) are unchecked ofstreams, and `sampler.mm:774,873` number a later
    design with `find_last_of('.')`/`rfind('.')`, so `./out/design` numbers into the directory part - CUDA writes
    `./out/design_2`.
12. **OpenDDE's contact probabilities** (CUDA `6c99cc1`): `af3/trunk.mm` `contactBins` (~812) hard-codes AF3's
    2.3125-21.6875 Å breaks; OpenDDE's distogram spans 2.25-25.75 Å, so the 8 Å cut lands near 9 and contact_probs
    read high (6MRR: 136 pairs above 0.5 against 98 within 8 Å). Use the model's own range, OpenDDE-v2 too.
13. **chain_pair_pae_min includes rows aligned on an ion** (CUDA `c94b68a`): `af3/output.mm:193-197` has no frame test;
    an ion's row should be null, as in AlphaFold 3.

14. **RF3's chirality gradient spikes near 180 degrees** (CUDA `5b0f078`). `af3/af3.metal:2178-2180` takes
    `(up*up - down*down) / 2 step` straight across atan2's jump, which gave 77,290 where the closed form gives 90 and
    occasionally tore a residue. Take the angle's change the short way round. Every RF3 fold moves slightly; on CUDA,
    samples with a bond over 0.5 A off fell from 10 to 3 of 400.
15. **README clone line** (CUDA `2ee09cf`): `README.md:36` clones without `--recursive` (build.sh stops with the fix).

## Already right in Metal (checked, nothing to do)

ESM2's third rotary frequency (`af3/esm2.mm:57`, CUDA `d5fea81`); rfd4p's chirality on every token, partial diffusion
from the input each design, and the per-step group permutation (CUDA `572860e`, `d8fa46e`, `3cb53d5`); Chai-1's f16
dual weights, OpenDDE's diffusion bias and Chai-1's template mask (CUDA `8bbb846`, `fa82b6e`, `d136a12`). The other
softmaxes have their second barrier (`ef2.metal:467,1315`, `af3.metal:679`).

Not applicable: embeddings/distogram saving (`1741bed`), relax (`ca2b635`), `--motif` (`fc4f4be`, `f6a40e3`),
`--update=multistep` (`9df1714`), training (`dbac659`, `6fce878`, `1c98d35`). Not audited: CUDA's scratch-aliasing
fixes (`bc4a90f`, `1bf9926`), which concern CUDA's own slots.

## Gates

Each port's `gate.py`, `metal/bench/gate.py` where a GEMM moved, and the `served` arms. Expected moves: item 4 moves
any AF2 job with an X; item 5 moves folds past 128 rows by rounding; items 2, 3, 9, 12, 13 move only the outputs they
name. Re-record a baseline only for a move a commit explains.
