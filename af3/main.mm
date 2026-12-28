// cf-af3 on Metal: the AlphaFold 3 lineage natively over cpp/featurise's input, a bundle read through its
// weight walk (cpp/featurise/af3_weights.h).
//
//   cf-af3 <input dir> --weights=<dir> --family=<model> [--out=fold.pdb] [--steps=200] [--recycles=3]
//                 [--samples=1] [--seed=N | --seeds=a,b] [--update=euler|exponential]
//                 [--schedule=karras|geometric] [--no-churn] [--sigma-max=X] [--af3-defaults]
//   cf-af3 --job=<job.json> --out=<pdb> [--model=boltz2] ...      (featurised in this process)
#include "af3.h"
#include "run_defaults.h"
#include "af3_weights.h"
#include "host.h"
#include "weights_dir.h"   // --weights=, and its old names rewritten
#include "output.h"
#include "standalone_api.h"
#include "msa_draw.h"
#include <unistd.h>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <climits>
#include <sstream>
#include <tuple>

extern const char* PORT_SOURCE;

namespace {
double ms(double since) { return (now() - since) * 1e3; }
uint64_t sampleSeed(uint64_t seed, int k) { return seed + ((uint64_t)k << 32); }

// --frames=DIR: each sampler step's prediction - the denoised positions, the picture the page draws - written to
// DIR/frame-SSSS.pdb through the input's template.pdb, superposed onto the first frame written (the prediction moves as
// it settles, not as the walk rotates it); at most 25 a fold, evenly spaced and always the last step
struct FrameWriter {
  static constexpr int MAX = 25;
  std::string dir; int stride = 1, steps = 0, written = 0;
  std::vector<std::string> lines; std::vector<size_t> slots;
  const int* gather = nullptr;     // OpenDDE: a residue slot's structural atom (residueAtomGather; -1 none), as the PDB's
  std::vector<double> reference; double refCentre[3] = {};
  static bool isAtom(const std::string& l) { return l.size() >= 66 && (!l.compare(0, 4, "ATOM") || !l.compare(0, 6, "HETATM")); }
  bool start(const std::string& inputDir, const std::string& d, int totalSteps, size_t templateSlots, size_t deviceSlots,
             const int* residueAtomGather = nullptr) {
    gather = residueAtomGather;
    std::ifstream tf(inputDir + "/template.pdb");
    if (!tf) { fprintf(stderr, "frames: no %s/template.pdb, none written\n", inputDir.c_str()); return false; }
    for (std::string l; std::getline(tf, l);) {
      lines.push_back(l);
      if (isAtom(l)) {
        const size_t spill = templateSpill(l);
        if (30 + 8 + spill > l.size()) die("frames: truncated template.pdb ATOM record");
        double raw = 0;
        try { raw = std::stod(l.substr(30, 8 + spill)); }
        catch (const std::exception&) { die("frames: invalid slot in template.pdb"); }
        if (!std::isfinite(raw) || raw < 0.0 || raw > (double)templateSlots) die("frames: template.pdb slot out of range");
        long long slotSigned = std::llround(raw);
        if (slotSigned < 0 || (size_t)slotSigned >= templateSlots)
          die("frames: template.pdb slot %lld out of range [0, %zu)", slotSigned, templateSlots);
        size_t slot = (size_t)slotSigned;
        if (gather && (gather[slot] < -1 || (gather[slot] >= 0 && (size_t)gather[slot] >= deviceSlots)))
          die("frames: residueAtomGather[%zu] = %d out of range [-1, %zu)", slot, gather[slot], deviceSlots);
        slots.push_back(slot);
      }
    }
    dir = d; steps = totalSteps; stride = std::max(1, (steps + MAX - 1) / MAX);
    return true;
  }
  void offer(const float* device, int step) {
    if (dir.empty() || slots.empty() || !(step % stride == 0 || step == steps)) return;
    // (the sampler's atoms: the residues' dense slots, or OpenDDE's structural atoms the PDB gathers them from)
    std::vector<long> at(slots.size());
    long top = 0;
    for (size_t a = 0; a < slots.size(); ++a) { at[a] = gather ? gather[slots[a]] : (long)slots[a]; top = std::max(top, at[a] + 1); }
    std::vector<float> x = download(device, (size_t)top * 3);
    std::vector<double> pts(slots.size() * 3);
    double c[3] = {};
    for (size_t a = 0; a < slots.size(); ++a)
      for (int d = 0; d < 3; ++d) { pts[a * 3 + d] = at[a] < 0 ? 0 : x[(size_t)at[a] * 3 + d]; c[d] += pts[a * 3 + d] / slots.size(); }
    for (size_t a = 0; a < slots.size(); ++a) for (int d = 0; d < 3; ++d) pts[a * 3 + d] -= c[d];
    if (reference.empty()) { reference = pts; for (int d = 0; d < 3; ++d) refCentre[d] = c[d]; }
    double R[9]; bestRotation(pts, reference, R);
    std::string out; char buf[32]; size_t a = 0;
    for (auto& line : lines) {
      if (a < slots.size() && isAtom(line)) {
        const double* p = &pts[a * 3];
        out += line.substr(0, 30);
        for (int d = 0; d < 3; ++d) {
          snprintf(buf, sizeof buf, "%8.3f", R[d * 3] * p[0] + R[d * 3 + 1] * p[1] + R[d * 3 + 2] * p[2] + refCentre[d]);
          out += buf;
        }
        const size_t tail = 54 + templateSpill(line);
        if (tail < line.size()) out += line.substr(tail);
        out += '\n'; ++a;
      } else { out += line; out += '\n'; }
    }
    char name[64]; snprintf(name, sizeof name, "/frame-%04d.pdb", step);
    writeWhole(dir + name, out.data(), out.size());
    ++written;
  }
};

struct Options {
  std::string out = "fold.pdb", seedsArg, frames;
  double recycleTolerance = 0;
  int steps = 200, recycles = 3, samples = 1, msaCap = 1024;
  uint64_t seed = 42; bool seedGiven = false, msaGiven = false;
  bool saveDistogram = false;   // --save-distogram: <stem>_distogram.npy, as AlphaFold 3's --save_distogram writes it
  // --save-embeddings: <stem>_single_embeddings.npy and _pair_embeddings.npy, the trunk's final single (tokens x Cs) and
  // pair (tokens x tokens x C), as AlphaFold 3's --save_embeddings writes them; --embeddings-only: those and no fold
  bool saveEmbeddings = false, embeddingsOnly = false;
};

// OpenDDE's head on the RESIDUES, as native OpenDDE v1 runs it (pair_output_space "residue": select_pair_output_branch
// hands the head the trunk's residue single and pair from before the structural expansion, the residue s_inputs, each
// residue's pseudo-beta and no structural attention bias). It ran on the structural sub-tokens, as af3-any-model's
// opendde_confidence does: a 60-residue chain read pLDDT 88.2 against native's 75.8-78.0 and the confidence barely moved
// between samples (cuda/af3, colabfold-cuda 1052807). xk (the structural atoms) is replaced by the residues' atoms.
ConfidenceOut structuralConfidence(Structural& st, const float* coords, std::vector<float>& xk, int nRes, int dense,
                                   const std::vector<int>& resAsym, bool lastSample) {
  (void)coords; (void)lastSample;       // (the structural pseudo-beta and the structural pair's release: not this head's)
  const int* gather = M.hostI("structural.residueAtomGather");
  ConfidenceOut ck;
  std::vector<float> xr((size_t)nRes * dense * 3, 0.f);
  for (size_t a = 0; a < (size_t)nRes * dense; ++a) {
    if (gather[a] < 0) continue;
    for (int d = 0; d < 3; ++d) xr[a * 3 + d] = xk[(size_t)gather[a] * 3 + d];
  }
  xk = std::move(xr);
  const int* rpb = M.hostI("batch.tokenAtomsToPseudoBeta.indices"); const float* rpm = M.hostF("batch.tokenAtomsToPseudoBeta.mask");
  std::vector<float> rbeta((size_t)nRes * 3, 0.f);
  for (int r = 0; r < nRes; ++r) if (rpm[r]) for (int d = 0; d < 3; ++d) rbeta[r * 3 + d] = xk[(size_t)rpb[r] * 3 + d];
  float* dRBeta = scratch<float>("main.rbeta", rbeta.size());
  upload(dRBeta, rbeta.data(), rbeta.size() * 4);
  Structural res{};
  res.n = nRes; res.single = st.resSingle; res.pair = st.resPair; res.targetFeat = st.resTargetFeat; res.bias = nullptr;
  res.seqMask = st.resSeqMask; res.pairMask = st.resPairMask; res.masks = st.resMasks;
  if (!res.pair || !res.single || !res.targetFeat) die("OpenDDE's confidence head: the trunk's residue outputs were not kept");
  DdeConfidence dc = ddeConfidence(res, dRBeta, dense, nRes, false, true);
  ck.plddt = std::move(dc.plddt);
  ck.pae = std::move(dc.pae); ck.pde = std::move(dc.pde);
  std::vector<float> term = std::move(dc.tmTerm), chainTerm = std::move(dc.tmChain);
  const std::vector<char> frame = tokenFrameMask(nRes);   // (pTM's anchors: AF3's pae_single_mask)
  ck.hasFrames = false;
  for (int i = 0; i < nRes; ++i) if (frame[i]) { ck.hasFrames = true; break; }
  auto reduce = [&](bool interOnly) {
    double bestTm = -1e30; bool any = false;
    for (int i = 0; i < nRes; ++i) {
      if (!frame[i]) continue;
      double tot = 0; int cnt = 0;
      for (int j = 0; j < nRes; ++j) { if (interOnly && resAsym[i] == resAsym[j]) continue; tot += term[(size_t)i * nRes + j]; ++cnt; }
      if (cnt && std::isnan(tot / cnt)) return (double)NAN;     // (std::max passes a NaN by: the score must not)
      if (cnt) { any = true; bestTm = std::max(bestTm, tot / cnt); }
    }
    return any ? bestTm : (double)NAN;
  };
  ck.ptm = reduce(false); ck.iptm = familyIptm(reduce(true));
  ck.tmTerm = std::move(chainTerm);   // (the chain-level scores': the interface term)
  const float* am = M.hostF("batch.predDenseAtomMask");
  double sum = 0, count = 0;
  for (size_t a = 0; a < ck.plddt.size(); ++a) if (am[a]) { sum += ck.plddt[a]; count += 1; }
  ck.meanPlddt = sum / std::max(count, 1.0);
  return ck;
}

// the fit check's factors (bytes at the peak per byte of the f32 pair and of the f32 MSA), measured on the M5 at 1044
// tokens with four templates and with a 1024-row alignment: 4.97 and 3.2 where the stacks run half - each rounded up
// (5.27 where they ran float, the control arm since removed). (Below ~600 tokens the fold's fixed costs dominate and the
// estimate reads up to 5% under; it is the long folds it decides.)
static const double AF3_MSA_FACTOR = 3.2, AF3_PAIR_FACTOR = 5.1;
static const double AF3_MSA_BLOCK_BYTES = 11.0 * ((size_t)64 << 20) * 2;      // (a deep read's block scratch: foldInput)
static const double OPENDDE_STRUCTURAL_FACTOR = 6;    // (OpenDDE: per byte of the structural f32 pair - foldInput)
int foldInput(const std::string& dir, Options o) {
  if (!o.frames.empty() && !mt::framesDirReady(o.frames)) return 1;
  double t0 = now();
  M.loadInput(dir);
  setOutputInput(dir);
  int n = (int)M.meta("batch.tokens"), dense = metaI("batch.dense");
  // a family's own rows a pass where its dialect says (msaDepth: OpenDDE 1,280, Boltz-2 16,384), else AF3's 1,024 -
  // o is this input's own copy, and a --msa= given wins (cuda/af3's af3.cu)
  if (!o.msaGiven && M.has("trunk.dialect.msaDepth")) o.msaCap = (int)M.meta("trunk.dialect.msaDepth");
  {   // the fit check (core.h foldFits): what is held now - the weights and the input - and the trunk's f32 pair and MSA,
      // times factors measured at 522 and 1044 tokens (metal/README.md)
    double pair = (double)n * n * metaI("trunk.embedder.pairChannels") * 4;
    // 🔴 THE ROWS THE TRUNK READS, by makeTrunk's own rules (trunk.mm): the fit check counted at most 1,024 (msaCap), where
    // protenix's count reads up to the whole pool and chai-1 up to 16,384 - a deep alignment then passed the check and
    // ran past the working set (cuda/'s twin ran out of memory on Mol-1, 1,456 tokens x 16,383 rows: colabfold-cuda cd5a37e)
    const int pool = (int)M.meta("batch.sequences");
    int rows = std::min({pool, o.msaCap, M.has("batch.numMsa") ? (int)M.meta("batch.numMsa") : o.msaCap});
    if (flag("trunk.dialect.chaiMsaFeatures") && M.has("batch.numMsa")) {
      const int asked = (int)M.meta("batch.numMsa");
      rows = std::min(pool, asked < 1024 ? asked : 16384);
    }
    if (flag("trunk.dialect.msaNativeSample") && M.has("batch.numMsa") && MSA_DRAW != "prefix") rows = pool;
    double msa = (double)rows * n * metaI("trunk.embedder.msaChannels") * 4;
    // (a deep read runs its MSA modules a block of rows at a time - trunk.mm msaBlocked, at the trunk's own rule - and holds
    // whole only the MSA (1 per byte of it) and the outer product's L and R: half, O/Cm - chai-1's grouped one, its L, R
    // and their group-major copies in float, 4 O/Cm. The blocks' own scratch does not grow with the alignment: a block
    // is ~64M elements whatever the rows (trunk.mm msaBlockRows), about eleven half buffers of it live at once.
    // MEASURED on the M2 (2026-12-08, 5CAJ chain A, 255 tokens x 7,721-7,842 rows, the MSA transition blocked too):
    // what the fold peaked at over allocated + the pair's + these whole terms was 0.95 GB protenix2, 1.24 mol1,
    // 1.32 boltz2, 1.14 chai1 - the constant below covers each. One token count: dev/DEEP-MSA.md)
    double msaFactor = AF3_MSA_FACTOR, blocks = 0;
    if (rows > 1024) {
      const double O = M.meta("trunk.msaBlocks.0.outerProductMean.outerChannels", 32), Cm = metaI("trunk.embedder.msaChannels");
      msaFactor = 1.0 + (flag("trunk.dialect.groupedOuterProduct") ? 4 * O / Cm : O / Cm);
      blocks = AF3_MSA_BLOCK_BYTES;
    }
    double peak = (double)allocated() + AF3_PAIR_FACTOR * pair + msaFactor * msa + blocks;
    // OpenDDE folds past its trunk on its structural tokens, and that is its peak - the refiner and then the confidence
    // head on the structural f32 pair, with the trunk's given back - so it is asked too, before the trunk runs (cuda/af3's
    // a71ca0eb). Measured on the M2 at 8 copies of 6MRR (544 residues, 1,040 structural tokens): the trunk's estimate
    // read 3.66 GB and the fold peaked at 11.08 in the confidence head's transition, 5.86 times the structural f32 pair
    // (1.66 GB) over what was held at this check
    if (flag("trunk.dialect.structuralTokens") && M.has("sbatch.tokens")) {
      const double ns = M.meta("sbatch.tokens");
      // (and the residue pair, kept through the diffusion for the confidence head)
      peak = std::max(peak, (double)allocated() + (OPENDDE_STRUCTURAL_FACTOR * ns * ns + (double)n * n) * metaI("trunk.embedder.pairChannels") * 4);
    }
    if (!foldFits("af3", peak)) { M.unloadInput(); return 1; }
  }
  ADA_RAW = flag("trunk.dialect.chaiAtomStack");
  // the seeds: --seeds, else the job's modelSeeds, else the one seed
  std::vector<uint64_t> seeds;
  uint64_t seed = !o.seedGiven && M.has("job.seed") ? (uint64_t)M.meta("job.seed") : o.seed;
  if (!o.seedsArg.empty()) {
    if (!parseSeedsList("--seeds", o.seedsArg, seeds)) { M.unloadInput(); return 1; }
  } else if (!o.seedGiven && M.has("job.seeds.count")) {
    for (int k = 0; k < metaI("job.seeds.count"); ++k) seeds.push_back((uint64_t)M.meta("job.seeds." + num(k)));
  } else seeds.push_back(seed);
  if (o.embeddingsOnly && seeds.size() != 1) { fprintf(stderr, "--embeddings-only requires exactly one seed (no confidence ranking)\n"); return 1; }
  printf("input: %d tokens\n", n);
  // target_feat, then the trunk's passes
  double f0 = now();
  float* tf = buildTargetFeat();
  Trunk t = makeTrunk(tf, o.msaCap);
  // 🔴 A TRUNK A SEED, WHERE THE TRUNK DEPENDS ON THE SEED (cuda/af3's seedGroups): AlphaFold 3 runs its whole model
  // once a seed, so each seed's trunk draws its own MSA rows every pass (msa_draw.h). Where nothing is drawn every
  // seed's trunk is the same trunk, and it runs once for all of them.
  std::vector<std::vector<uint64_t>> seedGroups;
  // (protenix's MC dropout is decided once a seed - mcDropoutApplies - so its trunk is the seed's own too)
  const double mcOdds = M.meta("trunk.dialect.recycleMcDropoutOdds", 0);
  const bool mcPossible = t.mcThreshold > 0 && mcOdds > 0;
  if (t.drawn || mcPossible) for (uint64_t s : seeds) seedGroups.push_back({s});
  else seedGroups.push_back(seeds);
  const int G = (int)seedGroups.size();
  if (t.native && t.drawn) printf("trunk: protenix's MSA draw - a count of 1 to %d rows %s%s\n", t.Smax,
                                  t.drawMode == "once" ? "once, for every pass" : "afresh each pass",
                                  G > 1 ? (", a trunk for each of " + std::to_string(G) + " seeds").c_str() : "");
  else if (t.drawn) printf("trunk: %d MSA rows drawn from %d %s%s\n", t.S, t.P, t.drawMode == "once" ? "once, for every pass" : "afresh each pass",
                           G > 1 ? (", a trunk for each of " + std::to_string(G) + " seeds").c_str() : "");
  // chai-1 counts its recycles as TOTAL passes (chai-lab's num_trunk_recycles), where AlphaFold 3's are passes after the
  // first: the page's 3 is chai-lab's own default of 3 passes
  const int lastPass = flag("trunk.dialect.recycleFromInit") ? std::max(1, o.recycles) - 1 : o.recycles;
  int passesRun = lastPass + 1;
  const bool structural = flag("trunk.dialect.structuralTokens");
  std::vector<int> resAsym(M.hostI("batch.asymId"), M.hostI("batch.asymId") + n);
  bool many = seeds.size() * (size_t)o.samples > 1;
  std::string ext = o.out.size() > 4 && o.out.substr(o.out.size() - 4) == ".cif" ? ".cif" : ".pdb";
  std::string stem = o.out.size() > 4 && o.out.substr(o.out.size() - 4) == ext ? o.out.substr(0, o.out.size() - 4) : o.out;
  double trunkMs = 0, diffMs = 0, confMs = 0, bestScore = -1e30, bestRank = -1e30;
  bool haveBest = false;
  ConfidenceOut best; std::vector<float> bestX, bestContact; Scores bestS{false, 0}; uint64_t bestSeed = 0; int bestSample = 0;
  std::vector<std::string> ranking;
  int runsAll = 0;
  for (int gi = 0; gi < G; ++gi) {
  double g0 = gi == 0 ? f0 : now();
  if (gi > 0) t = makeTrunk(tf, o.msaCap);          // (the last seed's was freed with its fold)
  t.drawSeed = (uint32_t)seedGroups[gi][0];     // (the high word is the sample's index, sampleSeed: not the trunk's)
  t.mcOn = mcPossible && lf::mcDropoutApplies(t.drawSeed, mcOdds);
  if (t.mcOn) printf("trunk: protenix's MC dropout on the recycled pair (seed %llu)\n", (unsigned long long)t.drawSeed);
  if (gi + 1 == G) releaseScratch({"targetFeat"});
  // --frames: each pass's contact map too (the page shows the trunk's after every recycle), a byte a pair;
  // --recycle-tolerance: stop once two consecutive passes moved the distogram's predicted distances less than it (the
  // page's rule, shared/af3/feature-convergence.js: one crossing is not enough)
  std::vector<float> lastDistances; std::vector<double> changes;
  for (int pass = 0; pass <= lastPass; ++pass) {
    if (pass == 0 && profiling()) profileStart();
    drawMsa(t);
    runTrunk(t);
    if (pass == 0 && profiling()) profileReport("trunk pass", 30);
    if (!o.frames.empty() && M.has("batch.contactClasses")) {
      std::vector<float> c = contactProbabilities(t);
      std::vector<unsigned char> c8(c.size());
      for (size_t k = 0; k < c.size(); ++k) c8[k] = (unsigned char)std::min(255.f, std::max(0.f, std::rint(c[k] * 255.f)));
      char name[64]; snprintf(name, sizeof name, "/contacts-%02d-of-%02d.u8", pass, lastPass + 1);
      writeWhole(o.frames + name, c8.data(), c8.size());
    }
    if (o.recycleTolerance > 0 && pass < lastPass) {
      std::vector<float> d = expectedDistances(t);
      if (!lastDistances.empty()) {
        double sum = 0; for (size_t k = 0; k < d.size(); ++k) { double e = d[k] - lastDistances[k]; sum += e * e; }
        changes.push_back(std::sqrt(sum / d.size()));
      } else changes.push_back(-1);
      lastDistances = d;
      size_t k = changes.size();
      if (k >= 3 && changes[k - 1] < o.recycleTolerance && changes[k - 2] < o.recycleTolerance) {
        printf("trunk: converged at %.2f A after %d passes\n", changes[k - 1], pass + 1);
        passesRun = pass + 1;
        break;
      }
    }
  }
  if (memoryReport()) {                    // the scratch the trunk held, largest first
    auto v = scratchList();
    std::sort(v.begin(), v.end(), [](auto& x, auto& y) { return x.second > y.second; });
    printf("memory: trunk scratch %.0f MB, peak %.0f MB (live %.0f):", scratchHeld() / 1e6, peakAllocated() / 1e6, peakLive() / 1e6);
    for (size_t k = 0; k < v.size() && k < 12; ++k) printf(" %s %.0f", v[k].first.c_str(), v[k].second / 1e6);
    printf("\n");
  }
  std::vector<float> contact = o.embeddingsOnly ? std::vector<float>() : contactProbabilities(t);
  // --save-distogram: the head's probabilities beside the structure, off this seed group's trunk - the residue tokens,
  // before OpenDDE's expansion
  // --save-embeddings beside it. A later seed group's files go to <name>.part and replace the first's only if that seed
  // ranks best (cuda/af3's npyPath), so the arrays are the written structure's trunk's
  std::vector<std::string> pending;
  auto npyPath = [&](const std::string& name) { if (gi == 0) return name; pending.push_back(name); return name + ".part"; };
  if (o.saveDistogram && !mt::isNullOutput(o.out)) saveDistogram(t, npyPath(stem + "_distogram.npy"));
  if (o.saveEmbeddings && !mt::isNullOutput(o.out)) {
    const size_t nt = t.n;
    std::vector<float> single = download(t.single, nt * t.Cs), pair = download(t.pair, nt * nt * t.C);
    for (auto [name, data, shape] : {std::tuple{npyPath(stem + "_single_embeddings.npy"), &single, std::vector<size_t>{nt, (size_t)t.Cs}},
                                     std::tuple{npyPath(stem + "_pair_embeddings.npy"), &pair, std::vector<size_t>{nt, nt, (size_t)t.C}}}) {
      FILE* f = openNpy(name, shape);
      if (fwrite(data->data(), sizeof(float), data->size(), f) != data->size()) die("cannot write %s", name.c_str());
      closeNpy(f, name);
    }
  }
  if (o.embeddingsOnly) {                     // (the trunk's arrays and nothing after it: one seed, one sample)
    freeTrunk(t);
    printf("embeddings: %s_single_embeddings.npy, %s_pair_embeddings.npy\n", stem.c_str(), stem.c_str());
    printf("fold: trunk %.1f ms (%d passes), embeddings only, total %.1f ms\n", ms(g0), passesRun, ms(t0));
    return 0;
  }
  for (float** p : {&t.msa, &t.prevSingle, &t.msaMask, &t.deletion}) if (*p) { release(*p); *p = nullptr; }
  if (t.msaRows) { release(t.msaRows); t.msaRows = nullptr; }
  if (t.msaPairedRows) { release(t.msaPairedRows); t.msaPairedRows = nullptr; }
  mt::sync();
  trunkMs += ms(g0);
  // OpenDDE: the expander and refiner, then the diffusion and its confidence head on the structural tokens (the
  // structural batch swapped in for them, and back out for the files)
  Structural st{};
  int nD = n;
  if (structural) { st = expandStructural(t); M.swapPrefix("batch.", "sbatch."); nD = st.n; }
  // the diffusion: every (seed, sample) through the denoiser together, up to ten a batch
  double d0 = now();
  DIFF_EXTRA_BIAS = structural ? st.bias : nullptr;
  if (structural) prepareDiffusion(st.single, st.pair, st.targetFeat, st.masks, nD);
  else prepareDiffusion(t.single, t.pair, flag("trunk.dialect.chaiTokenEmbedding") ? TARGET_FEAT_STRUCTURE : t.targetFeat, t.masks, n);
  std::vector<float> mask(M.hostF("batch.predDenseAtomMask"), M.hostF("batch.predDenseAtomMask") + (size_t)nD * dense);
  std::vector<int> pbIdx(M.hostI("batch.tokenAtomsToPseudoBeta.indices"), M.hostI("batch.tokenAtomsToPseudoBeta.indices") + nD);
  std::vector<float> pbMask(M.hostF("batch.tokenAtomsToPseudoBeta.mask"), M.hostF("batch.tokenAtomsToPseudoBeta.mask") + nD);
  std::vector<std::pair<uint64_t, int>> runs;
  for (uint64_t s : seedGroups[gi]) for (int k = 0; k < o.samples; ++k) runs.push_back({s, k});
  runsAll += (int)runs.size();
  const size_t perBatch = std::max<size_t>(o.samples, 10);
  size_t atoms3 = mask.size() * 3;
  resolveMotif(structural);                   // (--motif's atoms as this batch's dense slots)
  for (size_t c0 = 0; c0 < runs.size(); c0 += perBatch) {
    size_t cn = std::min(perBatch, runs.size() - c0);
    std::vector<uint64_t> batch;
    for (size_t k = 0; k < cn; ++k) batch.push_back(sampleSeed(runs[c0 + k].first, runs[c0 + k].second));
    double s0 = now();
    if (profiling()) profileStart();
    if (structural && c0 > 0) M.swapPrefix("batch.", "sbatch.");      // (the structural tokens again, for this batch)
    FrameWriter frames;
    if (!o.frames.empty() && c0 == 0 && gi == 0)
      frames.start(dir, o.frames, o.steps, (size_t)n * dense, (size_t)nD * dense,
                   structural ? M.hostI("structural.residueAtomGather") : nullptr);     // (the first batch's first sample)
    std::vector<float> xs = sample(o.steps, batch, mask, [&](const float* d, int step, int) { frames.offer(d, step); });
    if (structural) M.swapPrefix("batch.", "sbatch.");                 // (back to the residues, for the files)
    if (profiling()) profileReport("diffusion", 30);
    reportStages();
    diffMs += ms(s0);
    if (c0 + cn == runs.size())                 // the sampler's, after its last batch: the confidence head's pair track
      releaseScratch({"diffusion.", "dc.", "dt.", "dn.", "dec.", "enc.", "ab.", "ada.", "apl.", "pt.", "sample."});   // needs the room
    for (size_t k = 0; k < cn; ++k) {
      double s1 = now();
      std::vector<float> xk(xs.begin() + k * atoms3, xs.begin() + (k + 1) * atoms3);
      std::vector<float> beta((size_t)nD * 3);
      for (int r = 0; r < nD; ++r)
        for (int a = 0; a < 3; ++a)
          beta[r * 3 + a] = pbMask[r] ? xk[(size_t)pbIdx[r] * 3 + a] : 0.f;   // (rf3 too: its representative atom is the pseudo-beta, cc727dd)
      float* dBeta = scratch<float>("main.beta", beta.size());
      upload(dBeta, beta.data(), beta.size() * 4);
      if (profiling()) profileStart();
      const bool lastSample = c0 + k + 1 == runs.size();
      ConfidenceOut ck = structural ? structuralConfidence(st, dBeta, xk, t.n, dense, resAsym, lastSample)
                                    : confidenceHead(t, dBeta, lastSample);
      if (profiling()) profileReport("confidence", 30);
      confMs += ms(s1);
      Scores ss = structureScores(xk);
      double score = rankingScore(ck.ptm, ck.iptm, ss);
      const double rankKey = ck.hasFrames ? score : ck.meanPlddt;
      const double csvScore = std::isfinite(rankKey) ? rankKey : 0.0;
      uint64_t sd = runs[c0 + k].first; int sk = runs[c0 + k].second;
      if (many) {
        std::string path = mt::isNullOutput(o.out) ? o.out
          : stem + (seeds.size() > 1 ? "_seed" + std::to_string(sd) : std::string()) + "_sample" + std::to_string(sk) + ext;
        std::vector<size_t> order;
        try { order = writeStructure(path, xk, ck.plddt.data()); }        // (writeCif throws on a file it cannot open)
        catch (const std::exception& e) { die("%s", e.what()); }
        if (!mt::isNullOutput(path)) writeConfidenceFiles(path, order, n, dense, ck, contact, score, ss);
        printf("  seed %llu sample %d: mean pLDDT %.2f  pTM %.4f  ipTM %.4f  ranking %.4f -> %s\n", (unsigned long long)sd, sk,
               ck.meanPlddt, ck.ptm, ck.iptm, score, path.c_str());
        char row[96]; snprintf(row, sizeof row, "%llu,%d,%.17g", (unsigned long long)sd, sk, csvScore);
        ranking.push_back(row);
      }
      bool coordsFinite = true;
      for (float v : xk) if (!std::isfinite(v)) { coordsFinite = false; break; }
      if (!coordsFinite || !std::isfinite(ck.meanPlddt) || (ck.hasFrames && (!std::isfinite(score) || ck.ptm < -1)))
        die("sample %d: the fold is not finite (pLDDT %f, pTM %f) - a NaN upstream", sk, ck.meanPlddt, ck.ptm);
      if (!haveBest || rankKey > bestRank) {
        haveBest = true; bestRank = rankKey;
        bestScore = score; best = std::move(ck); bestX = std::move(xk); bestS = ss; bestSeed = sd; bestSample = sk;
        bestContact = contact;           // (its own trunk's: one a seed)
      }
    }
  }
  (void)d0;
  for (auto& name : pending) {
    if (bestSeed == seedGroups[gi][0]) rename((name + ".part").c_str(), name.c_str());
    else unlink((name + ".part").c_str());
  }
  freeDiffusion();
  if (structural) freeStructural(st);
  freeTrunk(t);
  }
  if (many && !mt::isNullOutput(o.out)) {
    FILE* rf = openOut(stem + "_ranking_scores.csv");
    fprintf(rf, "seed,sample,ranking_score\n");
    for (auto& r : ranking) fprintf(rf, "%s\n", r.c_str());
    closeOut(rf, stem + "_ranking_scores.csv");
    printf("  best: seed %llu sample %d\n", (unsigned long long)bestSeed, bestSample);
  }
  std::vector<size_t> order;
  try { order = writeStructure(o.out, bestX, best.plddt.data()); }
  catch (const std::exception& e) { die("%s", e.what()); }
  if (!mt::isNullOutput(o.out)) writeConfidenceFiles(o.out, order, n, dense, best, bestContact, bestScore, bestS);
  printf("mean pLDDT %.2f  pTM %.4f  ipTM %.4f  -> %s\n", best.meanPlddt, best.ptm, best.iptm, o.out.c_str());
  printf("fold: trunk %.1f ms (%d passes), diffusion %.1f ms (%d steps x %d), confidence %.1f ms, total %.1f ms\n", trunkMs,
         passesRun, diffMs, o.steps, runsAll, confMs, ms(t0));
  mt::sync();
  if (memoryReport()) {
    auto v = scratchList();
    std::sort(v.begin(), v.end(), [](auto& x, auto& y) { return x.second > y.second; });
    printf("memory: allocated %.0f MB now, peak %.0f MB (%.0f with released buffers in flight), scratch %.0f MB:", allocated() / 1e6,
           peakAllocated() / 1e6, peakLive() / 1e6, scratchHeld() / 1e6);
    for (size_t k = 0; k < v.size() && k < 16; ++k) printf(" %s %.0f", v[k].first.c_str(), v[k].second / 1e6);
    printf("\n");
  }
  releaseScratch();
  M.unloadInput();
  return 0;
}
}  // namespace

// Helico (colabfold-cpp f7a6a02: a protenix2 variant read with a contact map) is a model cpp/featurise now names and
// this port has not ported - its contact table into z_init, the adaptive LayerNorm's shift biases, the MSA stack skipped
// (colabfold-cuda 0f6075f) - so it is refused by name rather than folded without them
static bool helicoRefused(const std::string& family) {
  if (family != "helico") return false;
  fprintf(stderr, "helico is not ported to Metal (its contact conditioning is colabfold-cuda's alone): fold it with cf-af3 on CUDA\n");
  return true;
}

// --defaults: cpp/featurise/run_defaults.h - each model's own package's recycles, samples and steps where unset, and
// chai-1's second-order sampler
static bool applyRunDefaults(const std::string& family, bool setR, bool setS, bool setSteps, Options& o) {
  lf::RunDefaults d;
  const std::string name = lf::weights::dialectNamed(family).t->name;
  if (!lf::nativeRunSettings(name, d)) {
    fprintf(stderr, "--defaults: no run settings recorded for %s (%s) - set --recycles, --samples and --steps\n",
            name.c_str(), lf::nativeRunFamilies());
    return false;
  }
  if (!setR) o.recycles = d.recycles;
  if (!setS) o.samples = d.samples;
  if (!setSteps) o.steps = d.steps;
  if (d.secondOrder) CHAI_SECOND_ORDER = true;     // chai-1: chai-lab's sampler is second order (two calls a step)
  return true;
}

int foldMain(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: cf-af3 <input dir> --weights=<dir> --family=<model> [--out=fold.pdb]\n"); return 1; }
  std::string bundleDir, family, esmBundle;
  Options o;
  bool af3Defaults = false, modelDefaults = false, waitInput = false, detach = false, setR = false, setS = false, setSteps = false;
  std::string serveDir;
  for (int i = 2; i < argc; ++i) {
    const char* a = argv[i];
    if (!strncmp(a, "--weights=", 10)) bundleDir = a + 10;   // af3-any-model's checkpoint
    else if (!strncmp(a, "--family=", 9)) family = a + 9;
    else if (!strncmp(a, "--esm-weights=", 14)) esmBundle = a + 14;     // chai-1's ESM2 3B (af3-any-model's lm/esm2.bin.zst)
    else if (!strncmp(a, "--out=", 6)) o.out = a + 6;
    else if (!strncmp(a, "--steps=", 8)) { if (!parseIntArg("--steps", a + 8, 1, INT_MAX, o.steps)) return 1; setSteps = true; }
    else if (!strncmp(a, "--recycles=", 11)) { if (!parseIntArg("--recycles", a + 11, 0, INT_MAX, o.recycles)) return 1; setR = true; }
    else if (!strncmp(a, "--samples=", 10)) { if (!parseIntArg("--samples", a + 10, 1, 10000, o.samples)) return 1; setS = true; }
    else if (!strncmp(a, "--msa=", 6)) { if (!parseIntArg("--msa", a + 6, 1, INT_MAX, o.msaCap)) return 1; o.msaGiven = true; }
    else if (!strncmp(a, "--msa-draw=", 11)) {     // which rows a pass reads: pass (AF3's), once, prefix
      MSA_DRAW = a + 11;
      if (MSA_DRAW != "slot" && MSA_DRAW != "pass" && MSA_DRAW != "once" && MSA_DRAW != "prefix")
        die("--msa-draw=%s: not slot (the default), pass (AlphaFold 3's own), once or prefix", MSA_DRAW.c_str());
    }
    else if (!strncmp(a, "--seed=", 7)) { if (!parseU64Arg("--seed", a + 7, o.seed)) return 1; o.seedGiven = true; o.seedsArg.clear(); }
    else if (!strncmp(a, "--seeds=", 8)) { std::vector<uint64_t> tmp; if (!parseSeedsList("--seeds", a + 8, tmp)) return 1; o.seedsArg = a + 8; o.seedGiven = false; }
    else if (!strncmp(a, "--frames=", 9)) o.frames = a + 9;
    else if (!strncmp(a, "--recycle-tolerance=", 20)) { if (!parseDoubleArg("--recycle-tolerance", a + 20, 0.0, 1e9, o.recycleTolerance)) return 1; }
    else if (!strncmp(a, "--serve=", 8)) serveDir = a + 8;
    else if (!strcmp(a, "--flow")) { fprintf(stderr, "--flow: Flow was removed - every fold samples with diffusion (docs/AF3.md, \"Flow removed\")\n"); return 1; }
    else if (samplerFlag(a, SAMPLER)) {}
    else if (!strncmp(a, "--sigma-max=", 12)) { if (!parseDoubleArg("--sigma-max", a + 12, 0.0, 1e9, SAMPLER.sigmaMax)) return 1; }
    else if (!strcmp(a, "--af3-defaults")) af3Defaults = true;
    else if (!strcmp(a, "--defaults")) modelDefaults = true;      // the model's own package's (cpp/featurise/run_defaults.h)
    else if (!strncmp(a, "--score-pdb=", 12)) return scorePdbMain(a + 12);
    else if (!strncmp(a, "--wait-input", 12)) waitInput = true;
    else if (!strcmp(a, "--detach-output")) detach = true;
    else if (!strcmp(a, "--profile")) setProfiling(true);
    else if (!strcmp(a, "--mem")) setMemoryReport(true);
    else if (!strcmp(a, "--fast") || !strcmp(a, "--fold")) {}     // (--fast: the only path this port has)
    else if (!strcmp(a, "--exact")) {
      fprintf(stderr, "Error: --exact: af3 on Metal has one precision path (half storage, float32 accumulation)\n");
      return 1;
    }
    else if (!strcmp(a, "--no-fp8")) {}                    // (Apple GPUs have no FP8: nothing to turn off)
    else if (!strcmp(a, "--stages")) timeStages(true);     // the denoiser's stages timed, a sync between them
    else if (!strcmp(a, "--chai-second-order")) CHAI_SECOND_ORDER = true;     // chai-lab's two calls a step
    else if (!strcmp(a, "--save-distogram")) o.saveDistogram = true;
    else if (!strcmp(a, "--save-embeddings")) o.saveEmbeddings = true;
    else if (!strcmp(a, "--embeddings-only")) o.saveEmbeddings = o.embeddingsOnly = true;
    else { fprintf(stderr, "unknown flag %s\n", a); return 1; }
  }
  if (bundleDir.empty() || family.empty()) { fprintf(stderr, "--weights=<dir> --family=<model>\n"); return 1; }
  if (lf::isFloat32ExportOrExit(bundleDir)) { fprintf(stderr, "%s is a float32 export: Metal reads af3-any-model's checkpoint\n", bundleDir.c_str()); return 1; }
  if (helicoRefused(family)) return 1;
  if (af3Defaults && modelDefaults) { fprintf(stderr, "--af3-defaults and --defaults are two settings: give one\n"); return 1; }
  if (o.embeddingsOnly && (!o.frames.empty() || !serveDir.empty() || o.saveDistogram)) {
    fprintf(stderr, "--embeddings-only requires no frames, no server and no distogram\n"); return 1;
  }
  if (o.embeddingsOnly && mt::isNullOutput(o.out)) { fprintf(stderr, "--embeddings-only needs unique output paths on disk\n"); return 1; }
  if (af3Defaults) { if (!setR) o.recycles = 10; if (!setS) o.samples = 5; }
  if (modelDefaults && !applyRunDefaults(family, setR, setS, setSteps, o)) return 1;
  if (o.embeddingsOnly && o.samples != 1) {
    fprintf(stderr, "--embeddings-only requires one sample (use --samples=1 with multi-sample defaults)\n"); return 1;
  }
  if (serveDir.empty() && !o.frames.empty() && !mt::framesDirReady(o.frames)) return 1;
  double t0 = now();
  setSource("af3", PORT_SOURCE);
  {   // the bundle read as published, through the family's weight walk
    lf::weights::Shapes S; S.shape = Model::bundleShapes(bundleDir, true);
    std::vector<std::string> lines = lf::weights::af3WeightLines(family, S);
    M.loadBundleWalk(bundleDir, lines, halfWeight, derivedSource);
  }
  if (!esmBundle.empty()) M.loadBlobResident(esmBundle, "e", "esm2/blocks/");   // (its matrices resident as int8 codes)
  ADA_RAW = flag("trunk.dialect.chaiAtomStack");      // (chai-1's adaptive LayerNorm: its folded weights are built now)
  scanZeroWeights();     // (before prepareWeights retires what it folds: af3.h, dead modules)
  prepareWeights();
  // the trunk's and the confidence head's families of scratch (core.h shareScratch): the MSA stack's attention and outer
  // product are dead while the pair track runs, and the distogram's after it; the template stack and the confidence
  // head hold theirs around the pair track's turns
  shareScratch({{"pr.", "pair"}, {"grid.", "pair"}, {"tr.", "pair"}, {"st.", "pair"}, {"par.", "pair"}, {"msaatt.", "msa"},
                {"msatr.", "msa"}, {"opm.", "msa"}, {"gopm.", "msa"}, {"tmpl.", "tmpl"}, {"conf.", "conf"}, {"disto.", "disto"},
                {"contact.", "disto"}, {"emb.", "emb"}},
               {{"tmpl", "pair"}, {"conf", "pair"}});
  printf("weights: %.0f ms\n", ms(t0));
  if (memoryReport()) { mt::sync(); printf("memory: weights %.0f MB, allocated %.0f MB, live peak %.0f MB\n", M.weightBytes() / 1e6, allocated() / 1e6, peakLive() / 1e6); }
  if (waitInput) {      // the featuriser writes model.idx last (by a rename), or model.failed
    std::string dir = argv[1];
    std::string idx = dir + "/model.idx", failed = dir + "/model.failed";
    const pid_t parent = getppid();
    bool dirSeen = false;
    while (access(idx.c_str(), R_OK) != 0) {
      if (access(failed.c_str(), F_OK) == 0) { fprintf(stderr, "af3: the input's export failed\n"); return 1; }
      if (getppid() != parent) { fprintf(stderr, "af3: its parent is gone while waiting for %s\n", dir.c_str()); return 1; }
      if (access(dir.c_str(), F_OK) == 0) dirSeen = true;
      else if (dirSeen && errno == ENOENT) { fprintf(stderr, "af3: %s is gone\n", dir.c_str()); return 1; }
      usleep(1000);
    }
  }
  if (!serveDir.empty()) {
    // the job's flags: --out, --samples, --steps, --update, --schedule, --no-churn, --sigma-max, --frames, --recycles, --seed,
    // --seeds, --chai-second-order, --save-distogram, --save-embeddings, --motif
    const Options o0 = o; const SamplerOptions s0 = SAMPLER; const bool secondOrder0 = CHAI_SECOND_ORDER; const std::string draw0 = MSA_DRAW;
    serveJobs("af3", serveDir, [&](const std::string& input, const std::vector<std::string>& flags) {
      Options j = o0; SAMPLER = s0; CHAI_SECOND_ORDER = secondOrder0; MSA_DRAW = draw0; bool badFlag = false; j.out = "fold.pdb"; j.frames.clear();
      bool jR = false, jS = false, jSteps = false, jAf3 = false, jModel = false;
      for (auto& f : flags) {
        const char* a = f.c_str();
        if (!strncmp(a, "--out=", 6)) j.out = a + 6;
        else if (!strncmp(a, "--samples=", 10)) { if (!parseIntArg("--samples", a + 10, 1, 10000, j.samples)) return 1; jS = true; }
        else if (!strncmp(a, "--steps=", 8)) { if (!parseIntArg("--steps", a + 8, 1, INT_MAX, j.steps)) return 1; jSteps = true; }
        else if (!strcmp(a, "--af3-defaults")) jAf3 = true;
        else if (!strcmp(a, "--defaults")) jModel = true;
        else if (!strcmp(a, "--flow")) { fprintf(stderr, "--flow: Flow was removed (docs/AF3.md, \"Flow removed\")\n"); return 1; }
        else if (samplerFlag(a, SAMPLER, &badFlag)) {}
        else if (!strncmp(a, "--sigma-max=", 12)) { if (!parseDoubleArg("--sigma-max", a + 12, 0.0, 1e9, SAMPLER.sigmaMax)) return 1; }
        else if (!strncmp(a, "--frames=", 9)) j.frames = a + 9;
        else if (!strncmp(a, "--recycles=", 11)) { if (!parseIntArg("--recycles", a + 11, 0, INT_MAX, j.recycles)) return 1; jR = true; }
        else if (!strncmp(a, "--recycle-tolerance=", 20)) { if (!parseDoubleArg("--recycle-tolerance", a + 20, 0.0, 1e9, j.recycleTolerance)) return 1; }
        else if (!strncmp(a, "--seed=", 7)) { if (!parseU64Arg("--seed", a + 7, j.seed)) return 1; j.seedGiven = true; j.seedsArg.clear(); }
        else if (!strncmp(a, "--seeds=", 8)) { std::vector<uint64_t> tmp; if (!parseSeedsList("--seeds", a + 8, tmp)) return 1; j.seedsArg = a + 8; j.seedGiven = false; }
        else if (!strcmp(a, "--chai-second-order")) CHAI_SECOND_ORDER = true;
        else if (!strcmp(a, "--save-distogram")) j.saveDistogram = true;
        else if (!strcmp(a, "--save-embeddings")) j.saveEmbeddings = true;
        else if (!strncmp(a, "--msa-draw=", 11)) {     // (as the command's, but a bad one fails the job, not the server)
          MSA_DRAW = a + 11;
          if (MSA_DRAW != "slot" && MSA_DRAW != "pass" && MSA_DRAW != "once" && MSA_DRAW != "prefix") {
            fprintf(stderr, "--msa-draw=%s: not slot (the default), pass (AlphaFold 3's own), once or prefix\n", MSA_DRAW.c_str());
            return 1;
          }
        }
        else if (!strcmp(a, "--fast")) {}  // (the server's precision: it is the default)
        else {     // 🔴 refused by name: a flag this loop did not know folded as though it were not there
          fprintf(stderr, "%s: not a flag a served fold takes - a job sets the fold's own settings (--out, --samples, "
                          "--steps, --af3-defaults, --defaults, the sampler's, --sigma-max, --frames, --recycles, "
                          "--recycle-tolerance, --seed, --seeds, --chai-second-order, --save-distogram, --save-embeddings, --msa-draw); the rest are the "
                          "server's, given when it starts\n", a);
          return 1;
        }
      }
      if (badFlag) return 1;               // (the job fails; the server stays up)
      if (jAf3 && jModel) { fprintf(stderr, "--af3-defaults and --defaults are two settings: give one\n"); return 1; }
      if (jAf3) { if (!jR) j.recycles = 10; if (!jS) j.samples = 5; }
      if (jModel && !applyRunDefaults(family, jR, jS, jSteps, j)) return 1;
      return foldInput(input, j);
    });
    return 0;
  }
  int code = foldInput(argv[1], o);
  if (memoryReport()) printStats();
  if (detach) { printf("af3: done\n"); fflush(stdout); fflush(stderr); fclose(stdout); }
  return code;
}

int main(int argc, char** argv) {
  lf::canonicalWeightsArgs(argc, argv);   // (--bundle=, --int8=, --fold-bundle=, ...: the old names, cpp/featurise/weights_dir.h)
  if (argc == 2 && !strcmp(argv[1], "--specs-name")) { printf("%s\n", specsName("af3").c_str()); return 0; }
  // (before the standalone path fetches its weights: a model this port cannot fold is refused up front)
  for (int i = 1; i < argc; ++i) if (!strncmp(argv[i], "--model=", 8) && helicoRefused(argv[i] + 8)) return 1;
  // boltz2's modified residues of over 24 atoms keep every atom (the featuriser's --wide-tokens, colabfold-cuda dba764d):
  // everything here sized by batch.dense takes a wider token, and the pLDDT head's 24 slots are spread (confidence.mm)
  lf::standalone::WIDE_TOKENS = true;
  if (argc < 2 || !strncmp(argv[1], "--", 2) || !strcmp(argv[1], "-h")) return lf::standalone::main("af3", argc, argv, foldMain);
  return foldMain(argc, argv);
}
