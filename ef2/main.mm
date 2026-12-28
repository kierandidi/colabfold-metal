// cf-ef2 on Metal: ESMFold2 (ef2-fast-600m, ef2-fast-300m) natively - ESM-C and its shim, the inputs
// embedder, z_init and the pair trunk, the contact map, the diffusion sampler and the confidence head - over
// cpp/featurise's input (the same featuriser, compiled in: `cf-ef2 --job=... --out=...`).
//
//   cf-ef2 <input dir> --weights=<dir> --esmc-weights=<dir> [--out=fold.pdb] [--seed=N] [--steps=N]
#include "ef2.h"
#include "../cpp/structure.h"   // (loadChainNames)
#include "host.h"
#include "weights_dir.h"   // --weights=, and its old names rewritten
#include "standalone_api.h"
#include "walks.inc"        // (af3-any-model's ESMFold2 blobs, as published: cuda/ef2/make_walk.py's, the same bytes)
#include "small_walk.h"
#include "inference.h"     // (--lm-mask-rate and the other inference options: colabfold-cuda's header, verbatim)     // (Synthyra's ESMFold2 on ESM-C 600M/300M: the fast walk with their heads, as cuda/ef2's)
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <tuple>

extern const char* PORT_SOURCE;

namespace {
// passes: the trunk's (0: the checkpoint's recycles + 1, else 4)
// options: --lm-mask-rate, --lm-dropout, --msa-max-depth, --msa-column-mask-rate, --distogram-logits, --save-distogram,
// --confidence-arrays (inference.h), a served job's from the server's own
struct Opts { std::string dir, out = "fold.pdb", frames; uint64_t seed = 0; SamplerSettings sampler; int passes = 0;
              bool stepsGiven = false, profile = false, seedGiven = false; InferenceOptions options;
              // --save-embeddings: <stem>_single_inputs.npy (T x Si, the trunk reads s_inputs and updates only z) and
              // _pair_embeddings.npy (T x T x C, the trunk's z), as cuda/ef2 writes them; --embeddings-only: those alone
              bool saveEmbeddings = false, embeddingsOnly = false;
              int samples = 1; };   // (--samples=N: diffusion samples from the one trunk - cuda/ef2's, foldInput)

double ms(double since) { return (now() - since) * 1e3; }
void mem(const char* at) {        // (--mem: core's memoryReport)
  if (!memoryReport()) return;
  mt::sync();
  printf("  memory %-22s %6.2f GB held (scratch %.2f, weights %.2f)\n", at, allocated() / 1e9, scratchHeld() / 1e9, M.weightBytes() / 1e9);
}

// the fit check's factors, measured on the M5 at 522 and 1044 residues: the language model's stage holds the tower and
// its f32 pair (1.25 a pair byte and 0.1 GB), the trunk's has given the tower back (where its blocks run half 3.56 a pair
// byte since each update emits its next norm over its own input - 4.06 with a second buffer for it -, 5.14 where they ran
// float, a control arm since removed) - the larger stage is the peak
static const double EF2_PAIR_SLOW = 5.3;
static double ef2Peak(double held, double tower, double pair, bool parcae) {
  // (the released models' recycle: the float pair's blocks, and two pairs more - the language model's, kept for every
  // pass, and its injection - not measured, counted)
  return std::max(held + 1.25 * pair + 0.1e9, held - tower + (parcae ? EF2_PAIR_SLOW + 2 : 3.7) * pair);
}
bool KEEP_TOWER = false;      // (--serve: the next job reads it again)
int foldInput(const Opts& given) {
  // --seed, else the job's modelSeeds[0] (the featuriser's job.seed, af3's rule), else 0
  Opts o = given;
  if (!o.seedGiven && M.has("job.seed")) o.seed = (uint64_t)M.meta("job.seed");
  SamplerSettings sampler = o.sampler;
  const bool parcae = M.has("f/recycle/decay");      // (the released models: the language model's pair read every pass)
  const bool msaEncoder = M.meta("meta/msaBlocks", 0) > 0;
  InferenceOptions opts = o.options;
  if (opts.overrides()) {     // (cuda/ef2's refusals, the same sentences)
    if ((opts.msaDepth || opts.msaMask >= 0) && !msaEncoder) {
      fprintf(stderr, "--msa-max-depth and --msa-column-mask-rate require a model with an MSA encoder\n");
      return 1;
    }
  }
  if (opts.lmDropout < 0) opts.lmDropout = EF2_FOLD_LM_DROPOUT;
  if (msaEncoder && !opts.msaDepth) opts.msaDepth = (int)M.meta("meta/msaMaxDepth");
  // a bundle that states its sampler is sampled with its levels and churn, but not its meta/samplerSteps (the
  // checkpoint's inference_num_steps, model.forward's default): biohub's fold() runs 200, and so does this port
  if (M.has("meta/samplerSteps")) {
    sampler.gamma0 = M.meta("meta/samplerGamma0"); sampler.gammaMin = M.meta("meta/samplerGammaMin");
    sampler.noiseScale = M.meta("meta/samplerNoiseScale"); sampler.stepScale = M.meta("meta/samplerStepScale");
    sampler.p = M.meta("meta/samplerRho"); sampler.sMin = M.meta("meta/samplerSigmaMin");
    sampler.sMax = M.meta("meta/samplerSigmaMax"); sampler.maxSigma = M.meta("meta/samplerMaxSigma");
  }
  if (!o.frames.empty() && !framesDirReady(o.frames)) return 1;
  // --samples=N (cuda/ef2's): sample k is the sampler from seed + (k << 32), so sample 0 is the one-sample fold; each
  // is scored by the whole confidence head, the best written as --out and every one beside it as <stem>_sample<k>
  const int NSAMP = o.samples;
  if (NSAMP > 1 && (!o.frames.empty() || o.embeddingsOnly)) {
    fprintf(stderr, "--samples=N: one sample with %s\n", !o.frames.empty() ? "--frames" : "--embeddings-only");
    return 1;
  }
  int T = (int)M.meta("meta/tokens");
  cachePdbTemplate(o.dir + "/pdb.template");
  // the residual scale is the architecture's, sqrt(layers / 36) (esm's EsmcTransformerStack; biohub's 300M runs 0.912871)
  // (af3-any-model's ESM-C blob carries no header: its shapes say the tower - 80 blocks of 2560, heads of 64)
  int layers = 0;
  while (M.hasInt8("c/esmc/blocks/qkv/" + std::to_string(layers) + "/weights")) ++layers;
  const float residualScale = (float)std::sqrt(layers / 36.0);
  const int width = dimOf("c/esmc/embed/weights", 1);
  Esmc e{(int)M.meta("meta/lm_rows"), width, width / 64, (int)M.int8("c/esmc/blocks/fc2/0/weights").rows,
         layers, (int)M.meta("meta/pairChannels"), residualScale};
  printf("ESMFold2: %d tokens, %d atoms, %d tower rows\n", T, (int)M.meta("meta/atoms"), e.rows);
  int C = e.pair;
  // the fit check (core.h foldFits): what is held now - the weights and the input - and the f32 pair times a factor
  // measured at 522 and 1044 residues (metal/README.md)
  // (held: the allocations - the tower's int8 matrices are its mapped codes, no allocation - and the tower's own float
  // tensors, which bundleWeightBytes counts, so the trunk's stage subtracts what was counted here)
  if (!foldFits("ef2", ef2Peak((double)allocated(), KEEP_TOWER ? 0. : (double)M.bundleWeightBytes("c"),
                               (double)T * T * C * 4, parcae))) return 1;
  // the language model
  mt::DeviceBufGuard<float> lmZGuard(allocT<float>((size_t)T * T * C));
  float* lmZ = lmZGuard.get();
  double t0 = now();
  if (o.profile) profileStart();
  const int* ids = Ii("lm/ids");
  if (opts.lmMask > 0 && !e.rows) {
    fprintf(stderr, "--lm-mask-rate masks the language model's rows, and this input has none (no protein chain)\n");
    return 1;
  }
  if (opts.lmMask > 0) {      // (cuda/ef2's maskLmK: the same draw from the seed)
    int* masked = scratch<int>("shim.masked", e.rows);
    run1d("ef2_mask_lm", e.rows, MaskLmArgs{ids, masked, o.seed, (uint)e.rows, (float)opts.lmMask});
    ids = masked;
  }
  languageModel(e, ids, Ii("lm/sequence_id"), Ii("lm/token_to_row"), T, lmZ);
  mt::sync();
  if (o.profile) profileReport("language model");
  printf("language model %.1f ms\n", ms(t0));
  releaseScratch({"esmc.", "shim.", "tower."});      // (tower.: the resident tower's expanded matrices, ~140 MB at 6B)
  // (the tower's matrices are its mapped codes, no allocation, and its few float tensors stay)
  // the inputs embedder
  int A = (int)M.meta("meta/atoms"), Si = (int)M.meta("meta/singleInputs");
  mt::DeviceBufGuard<float> sInputsGuard(allocT<float>((size_t)T * Si));
  float* sInputs = sInputsGuard.get();
  t0 = now();
  inputsEmbedder(T, A, sInputs, Si);
  printf("inputs embedder %.1f ms\n", ms(t0));
  releaseScratch({"atom.", "embed."});
  mem("language model");
  // z_init and the trunk
  mt::DeviceBufGuard<float> ziGuard(allocT<float>((size_t)T * T * C));
  float* zi = ziGuard.get();
  // the experimental models' language-model dropout (cuda/ef2's zInitLmDropout): biohub's fold() sets lm_dropout 0.3
  // on this tier too, and EsmFold2ExperimentalModel drops out lm_z ONCE before adding it to z_init - one mask a fold,
  // the same draw as CUDA's (stream "LZ", indexed by the element's place in the pair). The released models' recycle
  // drops out its own injection each pass (foldingTrunk)
  if (!parcae && opts.lmDropout > 0) {
    const size_t n = (size_t)T * T * C;
    run1d("ef2_dropout", n, DropoutArgs{lmZ, lmZ, n, o.seed, 0x4c5aull, (float)opts.lmDropout, 0});
  }
  zInit(T, C, sInputs, Si, parcae ? nullptr : lmZ, zi);
  if (msaEncoder) {        // the full ESMFold2: the alignment's encoder over z_init, which it replaces
    double m0 = now();
    const int depth = opts.msaDepth; const float maskRate = (float)opts.msaMask;
    msaEncode(zi, sInputs, T, C, Si, o.seed, 0, depth, maskRate);
    if ((int)M.meta("meta/msa_depth") > depth)     // (each pass its own row draw: ef2.h)
      EF2_PASS_MSA = [=](float* z0, int pass) {
        zInit(T, C, sInputs, Si, nullptr, z0);
        msaEncode(z0, sInputs, T, C, Si, o.seed, pass, depth, maskRate);
      };
    mt::sync();
    printf("msa encoder %.1f ms (%d rows)\n", ms(m0), std::min((int)M.meta("meta/msa_depth"), depth));
  }
  if (!parcae) { lmZGuard.reset(); lmZ = nullptr; }
  mt::DeviceBufGuard<float> zGuard(allocT<float>((size_t)T * T * C));
  float* z = zGuard.get();
  struct PassMsaGuard { ~PassMsaGuard() { EF2_PASS_MSA = nullptr; } } passMsaGuard;
  t0 = now();
  if (o.profile) profileStart();
  int loops = o.passes > 0 ? o.passes : M.has("meta/loops") ? (int)M.meta("meta/loops") + 1 : 4;
  foldingTrunk(T, C, zi, z, loops, lmZ, o.seed, (float)opts.lmDropout);
  EF2_PASS_MSA = nullptr;
  if (lmZ) { lmZGuard.reset(); lmZ = nullptr; }
  mt::sync();
  if (o.profile) profileReport("trunk", 25);
  printf("trunk %.1f ms\n", ms(t0));
  mem("trunk");
  ziGuard.reset(); zi = nullptr;
  releaseScratch({"ftri.", "ftr.", "frec.", "eln.", "trunk.", "zi."});     // (eln.: the emitted norm, held through the sampler before)
  if (o.saveEmbeddings) {
    const std::string stem = outStem(o.out);
    for (auto [name, p, shape] : {std::tuple{stem + "_single_inputs.npy", (const float*)sInputs, std::vector<size_t>{(size_t)T, (size_t)Si}},
                                  std::tuple{stem + "_pair_embeddings.npy", (const float*)z, std::vector<size_t>{(size_t)T, (size_t)T, (size_t)C}}}) {
      size_t count = 1; for (size_t d : shape) count *= d;
      std::vector<float> v = download(p, count);
      FILE* f = openNpy(name, shape);
      if (fwrite(v.data(), sizeof(float), v.size(), f) != v.size()) die("cannot write %s", name.c_str());
      closeNpy(f, name);
    }
    if (o.embeddingsOnly) {
      printf("embeddings: %s_single_inputs.npy, %s_pair_embeddings.npy\n", stem.c_str(), stem.c_str());
      return 0;
    }
  }
  // the contact map, then the sampler
  std::vector<float> contacts = contactMap(z, T, C);
  // --save-distogram: <stem>_distogram.npy, the head's probabilities - the file cf-af3 and cf-af2 write; --distogram-logits:
  // <stem>_distogram_logits.npy, the logits (cuda/ef2's)
  const std::string stem = outStem(o.out);
  if ((opts.distogramProbs || opts.distogram) && !mt::isNullOutput(o.out))
    saveDistogram(z, T, C, opts.distogram ? stem + "_distogram_logits.npy" : "", opts.distogramProbs ? stem + "_distogram.npy" : "");
  releaseScratch({"dg."});
  if (!o.frames.empty() && !contacts.empty()) {
    std::vector<unsigned char> bytes(contacts.size());
    for (size_t k = 0; k < contacts.size(); ++k) bytes[k] = (unsigned char)std::min(255.f, std::max(0.f, std::round(contacts[k] * 255.f)));
    std::string path = o.frames + "/contacts-00-of-01.u8";
    FILE* f = fopen((path + ".tmp").c_str(), "wb");      // (its directory is the worker's: gone, it is said, not a crash)
    if (!f) fprintf(stderr, "ef2: cannot write %s - its directory is gone\n", path.c_str());
    else {
      const bool ok = fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size() && !ferror(f);
      const bool closed = fclose(f) == 0;
      if (ok && closed) {
        if (rename((path + ".tmp").c_str(), path.c_str()) != 0) unlink((path + ".tmp").c_str());
      } else {
        unlink((path + ".tmp").c_str());
        fprintf(stderr, "ef2: failed writing %s\n", path.c_str());
      }
    }
  }
  t0 = now();
  Denoiser dn = makeDenoiser(T, A, z, sInputs);
  struct DenoiserGuard { Denoiser* p; ~DenoiserGuard() { if (p) freeDenoiser(*p); } } dnGuard{&dn};
  mem("denoiser built");
  int stepsRun = 0;
  std::function<void(const float*, int, int)> onStep;
  std::vector<double> frameRef; double frameCentre[3] = {};
  std::vector<float> frameMask;
  if (!o.frames.empty()) {
    frameMask = download(dn.atoms.ctx.mask, A);
    onStep = [&](const float* dd, int step, int steps) {     // each step's prediction, superposed onto the first
      std::vector<float> x = download(dd, (size_t)A * 3);
      std::vector<double> pts; std::vector<int> live;
      for (int a = 0; a < A; ++a) if (frameMask[a] > 0) { live.push_back(a); for (int k = 0; k < 3; ++k) pts.push_back(x[a * 3 + k]); }
      double c[3] = {};
      for (size_t q = 0; q < live.size(); ++q) for (int k = 0; k < 3; ++k) c[k] += pts[q * 3 + k] / live.size();
      for (size_t q = 0; q < live.size(); ++q) for (int k = 0; k < 3; ++k) pts[q * 3 + k] -= c[k];
      if (frameRef.empty()) { frameRef = pts; for (int k = 0; k < 3; ++k) frameCentre[k] = c[k]; }
      double R[9]; bestRotation(pts, frameRef, R);
      std::vector<float> moved = x;
      for (size_t q = 0; q < live.size(); ++q) {
        const double* p = &pts[q * 3];
        for (int k = 0; k < 3; ++k) moved[live[q] * 3 + k] = (float)(R[k * 3] * p[0] + R[k * 3 + 1] * p[1] + R[k * 3 + 2] * p[2] + frameCentre[k]);
      }
      char name[64]; snprintf(name, sizeof name, "/frame-%04d-%04d.pdb", step, steps);
      std::string path = o.frames + name;
      if (!writePdbFrame(o.dir + "/pdb.template", path, moved))
        fprintf(stderr, "ef2: cannot write %s (skipping frame)\n", path.c_str());
    };
  }
  if (o.profile) profileStart();
  std::vector<uint64_t> sampleSeeds;            // (samples 1 ..: the same denoiser, the sampler's seed + (k << 32))
  for (int k = 0; k < NSAMP; ++k) sampleSeeds.push_back(o.seed + ((uint64_t)k << 32));
  std::vector<std::vector<float>> moreCoords = sampleMany(dn, sampler, sampleSeeds, &stepsRun, onStep);   // (walked together)
  std::vector<float> coords = std::move(moreCoords[0]);
  moreCoords.erase(moreCoords.begin());
  if (o.profile) profileReport("sampler", 30);
  mem("sampler");
  dnGuard.p = nullptr;
  freeDenoiser(dn);
  releaseScratch({"dc.", "dtr.", "tb.", "dn.", "atom.", "ada."});
  if (NSAMP > 1) printf("sampler %.1f ms (%d steps x %d samples)\n", ms(t0), stepsRun, NSAMP);
  else printf("sampler %.1f ms (%d steps)\n", ms(t0), stepsRun);
  if (!M.has("f/confidence/pae")) die("the weights carry no confidence head");
  t0 = now();
  mt::DeviceBufGuard<float> xdGuard(uploadNew(coords.data(), (size_t)A * 3));
  float* xd = xdGuard.get();
  if (o.profile) profileStart();
  // (the head takes the trunk's z and builds its pair in place: with several samples a host copy of z is taken before
  // sample 0's call, which then runs exactly as a one-sample fold's, and each later sample gets a fresh z from it)
  const int* asymH = M.hostI("asym_id"); bool chains = false; for (int t = 1; t < T; ++t) chains |= asymH[t] != asymH[0];
  auto rankScore = [&](const Confidence& c) { return chains ? 0.8 * c.iptm + 0.2 * c.ptm : c.ptm; };
  const bool writing = !mt::isNullOutput(o.out);
  std::vector<float> zCopy; if (NSAMP > 1) zCopy = download(z, (size_t)T * T * C);
  Confidence conf; int best = 0;
  bool haveBest = false;
  double bestRank = -INFINITY;
  for (int k = 0; k < NSAMP; ++k) {
    if (k) { zGuard.reset(uploadNew(zCopy.data(), zCopy.size())); upload(xd, moreCoords[k - 1].data(), (size_t)A * 12); }
    float* zRaw = zGuard.take();
    z = nullptr;
    Confidence c = confidenceHead(T, A, zRaw, sInputs, Si, xd, opts.scores && writing);
    if (NSAMP == 1) { conf = std::move(c); break; }
    const double rs = rankScore(c);
    printf("  sample %d: mean pLDDT %.2f  pTM %.4f", k, 100 * c.meanPlddt, c.ptm);
    if (chains) printf("  ipTM %.4f", c.iptm);
    printf("  ranking %.4f\n", rs);
    if (writing) {
      const std::string nm = stem + "_sample" + std::to_string(k) + o.out.substr(stem.size());
      std::vector<float> bk(A); for (int a = 0; a < A; ++a) bk[a] = 100.f * c.plddtAtom[a];
      writePdb(o.dir + "/pdb.template", nm, k ? moreCoords[k - 1] : coords, &bk);
      writeConfidences(nm, T, c, contacts);
    }
    if (k == 0 || (std::isfinite(rs) && (!haveBest || rs > bestRank))) {
      conf = std::move(c); best = k;
      if (std::isfinite(rs)) { haveBest = true; bestRank = rs; }
    }
  }
  zCopy = {};
  if (NSAMP > 1) { printf("best: sample %d\n", best); if (best) coords = moreCoords[best - 1]; }
  if (o.profile) profileReport("confidence", 25);
  mem("confidence");
  printf("confidence %.1f ms\n", ms(t0));
  std::vector<float> bf(A);
  for (int a = 0; a < A; ++a) bf[a] = 100.f * conf.plddtAtom[a];
  printf("mean pLDDT %.2f  pTM %.4f", 100 * conf.meanPlddt, conf.ptm);
  if (chains) printf("  ipTM %.4f", conf.iptm);
  printf("\n");
  writePdb(o.dir + "/pdb.template", o.out, coords, &bf);
  if (writing) writeConfidences(o.out, T, conf, contacts);   // (as af3's: no <stem>_*.json beside /dev/null)
  if (writing && !conf.pairChainsIptm.empty()) {      // --confidence-arrays: cuda/ef2's five .npy beside the fold
    const size_t nc = (size_t)std::lround(std::sqrt((double)conf.pairChainsIptm.size()));
    auto npy = [&](const std::string& name, const std::vector<float>& v, const std::vector<size_t>& shape) {
      FILE* f = openNpy(stem + name, shape);
      if (fwrite(v.data(), sizeof(float), v.size(), f) != v.size()) die("cannot write %s", (stem + name).c_str());
      closeNpy(f, stem + name);
    };
    npy("_plddt.npy", conf.plddtToken, {(size_t)T});
    npy("_pae.npy", conf.pae, {(size_t)T, (size_t)T});
    npy("_ptm.npy", {(float)conf.ptm}, {});
    npy("_iptm.npy", {(float)conf.iptm}, {});
    npy("_pair_chains_iptm.npy", conf.pairChainsIptm, {nc, nc});
  }
  printf("-> %s\n", o.out.c_str());
  mt::sync();
  zGuard.reset(); sInputsGuard.reset(); xdGuard.reset();
  releaseScratch();
  return 0;
}


bool DETACH = false;
// 🔴 ONE PRECISION PATH: the shared front end hands a fold --exact where the command names it (and nothing otherwise), and there is
// no float32 path here to give --exact - refused rather than folded on the half path under its name
void refuseExact() {
  fprintf(stderr, "Error: --exact: ef2 on Metal has one precision path (half storage, float32 accumulation)\n");
}
// --defaults: biohub's own ESMFold2Processor.fold (esm 3.5.0) - num_loops 20, so 21 trunk passes where --passes is
// unset; its 200 steps are already the default (ef2.h). cuda/ef2's RUN_DEFAULT_PASSES
constexpr int RUN_DEFAULT_PASSES = 21;
// --passes=N: the trunk's passes (N >= 1: anything else would have been the checkpoint's in silence)
bool passesFlag(const char* a, int& passes) {
  return mt::parseIntArg("--passes", a + 9, 1, INT_MAX, passes);
}
// --samples=N, 1 <= N <= 64 (cuda/ef2's)
bool samplesFlag(const char* v, int& n) {
  return mt::parseIntArg("--samples", v, 1, 64, n);
}
int foldMain(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: cf-ef2 <input dir> --weights=<dir> --esmc-weights=<dir> [--out=fold.pdb]\n"); return 1; }
  std::string foldBundle, esmcBundle, serveDir;
  bool waitInput = false, defaults = false;
  Opts o; o.dir = argv[1];
  for (int i = 2; i < argc; ++i) {
    const char* a = argv[i];
    if (!strncmp(a, "--weights=", 10)) foldBundle = a + 10;              // af3-any-model's esmfold2/<name>
    else if (!strncmp(a, "--esmc-weights=", 15)) esmcBundle = a + 15;    // ...and its ESM-C tower
    else if (!strncmp(a, "--out=", 6)) o.out = a + 6;
    else if (!strncmp(a, "--seed=", 7)) { if (!mt::parseU64Arg("--seed", a + 7, o.seed)) return 1; o.seedGiven = true; }
    else if (!strncmp(a, "--steps=", 8)) { if (!mt::parseIntArg("--steps", a + 8, 1, INT_MAX, o.sampler.steps)) return 1; o.stepsGiven = true; }
    else if (!strncmp(a, "--samples=", 10)) { if (!samplesFlag(a + 10, o.samples)) return 1; }
    else if (samplerFlag(a, o.sampler)) {}                       // --schedule=, --update=, --no-churn (diffusion.mm)
    else if (!strncmp(a, "--frames=", 9)) o.frames = a + 9;
    else if (!strncmp(a, "--serve=", 8)) serveDir = a + 8;
    else if (!strncmp(a, "--wait-input", 12)) waitInput = true;
    else if (!strncmp(a, "--passes=", 9)) { if (!passesFlag(a, o.passes)) return 1; }
    else if (!strcmp(a, "--defaults")) defaults = true;
    else if (msaDrawFlag(a)) {}                                  // --msa-draw=slot|native (trunk.mm)
    else if (!strcmp(a, "--profile")) o.profile = true;
    else if (int r = o.options.flag(a)) { if (r < 0) return 1; }   // (inference.h: --save-distogram among them)
    else if (!strcmp(a, "--save-embeddings")) o.saveEmbeddings = true;
    else if (!strcmp(a, "--embeddings-only")) o.saveEmbeddings = o.embeddingsOnly = true;
    else if (!strcmp(a, "--mem")) setMemoryReport(true);
    else if (!strcmp(a, "--detach-output")) DETACH = true;
    else if (!strncmp(a, "--inputs-window=", 16)) { int w = 0; if (!mt::parseIntArg("--inputs-window", a + 16, 0, INT_MAX, w)) return 1; INPUTS_HALF_WINDOW = w > 0 ? w / 2 : 1 << 30; }
    else if (!strcmp(a, "--exact")) { refuseExact(); return 1; }
    // (--fast: the one path; --no-fp8: Apple GPUs have no FP8; --warm=: the front end's, read by nothing here)
    else if (!strcmp(a, "--fast") || !strcmp(a, "--no-fp8") || !strncmp(a, "--warm=", 7)) {}
    else { fprintf(stderr, "unknown flag %s\n", a); return 1; }
  }
  if (o.saveEmbeddings && (!serveDir.empty() || !o.frames.empty() || mt::isNullOutput(o.out))) {
    fprintf(stderr, "embedding export requires one local job with fixed passes and an output prefix\n");   // (cuda/ef2's)
    return 1;
  }
  if (serveDir.empty() && !o.frames.empty() && !mt::framesDirReady(o.frames)) return 1;
  if (o.embeddingsOnly && (o.options.distogram || o.options.distogramProbs || o.options.scores)) {   // (it stops at the trunk)
    fprintf(stderr, "--embeddings-only stops before the distogram and the confidence head: no --distogram-logits, "
                    "--save-distogram or --confidence-arrays\n");
    return 1;
  }
  if (foldBundle.empty() || esmcBundle.empty()) { fprintf(stderr, "--weights=<dir> and --esmc-weights=<dir>\n"); return 1; }
  if (lf::isFloat32ExportOrExit(foldBundle)) { fprintf(stderr, "%s is a float32 export: Metal reads af3-any-model's checkpoint\n", foldBundle.c_str()); return 1; }
  if (defaults && o.passes == 0) o.passes = RUN_DEFAULT_PASSES;
  if (o.profile) setProfiling(true);
  double tStart = now();
  setSource("ef2", PORT_SOURCE);
  shareScratch({{"ftri.big", "tri"}, {"ftr.g", "tr"}, {"frec.", "rec"}}, {});
  // the weights, decoded on the device: every large tensor straight to float16, but the confidence head's own
  // projections, which stay float32
  auto asHalf = [](const std::string& n, size_t elements) {
    if (n == "c/embed/weights" || n == "f/featuriser/relPos" || n == "f/msaEncoder/embed" ||
        n.find("/outerProductMean/output") != std::string::npos)
      return false;
    if (n.rfind("f/confidence/", 0) == 0 && n.rfind("f/confidence/blocks/", 0) != 0) return false;
    if (n == "f/diffusionAtomEncoder/coordsLinear" || n == "f/diffusionAtomDecoder/outputLinear") return true;
    return elements >= 2048;
  };
  // a folding model: af3-any-model's esmfold2/<name>.bin.zst (its shim beside it, <name>.lm.npz) read as published
  // through its generated walk (walks.inc)
  {
    std::string base = Model::blobPath(foldBundle);
    size_t slash = base.rfind('/');
    if (slash != std::string::npos) base = base.substr(slash + 1);
    if (base.size() < 8 || base.compare(base.size() - 8, 8, ".bin.zst") != 0)
      die("%s: expected a *.bin.zst weight blob, got %s", foldBundle.c_str(), base.c_str());
    base.resize(base.size() - 8);       // (.bin.zst)
    // (af3-any-model's int8 form of a blob - <name>.int8.bin.zst, as the AF3 lineage's and as cpp/'s fetcher takes
    // ESMFold2.1 - holds the same records quantised with a scale each, decoded on the device: the same walk)
    if (base.size() > 5 && !base.compare(base.size() - 5, 5, ".int8")) base.resize(base.size() - 5);
    // (ESMFold2.1's blobs are 2.0's records with a retrained confidence head, so they read through 2.0's walks)
    const std::vector<std::string>* walk = base == "esmfold2" || base == "esmfold2_1" ? &walk_esmfold2()
                                         : base == "esmfold2_fast" || base == "esmfold2_1_fast" ? &walk_esmfold2_fast() : nullptr;
    const bool small = base == "esmfold2_lm600m" || base == "esmfold2_lm300m";
    if (!walk && !small)
      die("%s: no weight walk for %s (esmfold2, esmfold2_fast, esmfold2_1, esmfold2_1_fast, esmfold2_lm600m, esmfold2_lm300m)",
          foldBundle.c_str(), base.c_str());
    if (small) {
      std::vector<std::string> lines;
      try { lines = walk_esmfold2_small(Model::bundleShapes(foldBundle), base == "esmfold2_lm600m"); }
      catch (const std::exception& e) { die("%s: %s", foldBundle.c_str(), e.what()); }
      M.loadBundleWalk(foldBundle, lines, asHalf);
    } else M.loadBundleWalk(foldBundle, *walk, asHalf);
  }
  prepareTrunkWeights();
  prepareAtomWeights();
  prepareDiffusionWeights();
  // the tower: af3-any-model's lm/esmc*.bin.zst, its int8 blocks resident as published (expanded a GEMM at a time)
  M.loadBlobResident(esmcBundle, "c", "esmc/blocks/");
  if (!serveDir.empty()) {
    KEEP_TOWER = true;
    const std::string draw0 = EF2_MSA_DRAW; const int window0 = INPUTS_HALF_WINDOW;
    serveJobs("ef2", serveDir, [&](const std::string& input, const std::vector<std::string>& flags) {
      Opts j = o; j.dir = input; j.out = "fold.pdb"; j.frames.clear(); EF2_MSA_DRAW = draw0; INPUTS_HALF_WINDOW = window0;
      bool badFlag = false, jobDefaults = false, jobPasses = false;
      for (auto& f : flags) {
        if (!f.compare(0, 6, "--out=")) j.out = f.substr(6);
        else if (f == "--defaults") jobDefaults = true;
        else if (!f.compare(0, 7, "--seed=")) { if (!mt::parseU64Arg("--seed", f.c_str() + 7, j.seed)) return 1; j.seedGiven = true; }
        else if (!f.compare(0, 8, "--steps=")) { if (!mt::parseIntArg("--steps", f.c_str() + 8, 1, INT_MAX, j.sampler.steps)) return 1; j.stepsGiven = true; }
        else if (!f.compare(0, 10, "--samples=")) { if (!samplesFlag(f.c_str() + 10, j.samples)) return 1; }
        else if (!f.compare(0, 9, "--passes=")) { jobPasses = true; if (!passesFlag(f.c_str(), j.passes)) return 1; }
        else if (samplerFlag(f.c_str(), j.sampler, &badFlag)) {}
        else if (!f.compare(0, 9, "--frames=")) j.frames = f.substr(9);
        else if (int r = j.options.flag(f)) { if (r < 0) return 1; }     // (inference.h, --save-distogram among them)
        else if (msaDrawFlag(f.c_str())) {}
        else if (!f.compare(0, 16, "--inputs-window=")) { int w = 0; if (!mt::parseIntArg("--inputs-window", f.c_str() + 16, 0, INT_MAX, w)) return 1; INPUTS_HALF_WINDOW = w > 0 ? w / 2 : 1 << 30; }
        else if (f == "--fast") {}         // (the only path this port has)
        else {     // 🔴 refused by name: a flag this loop did not know folded as though it were not there
          fprintf(stderr, "%s: not a flag a served fold takes - a job sets the fold's own settings (--out, --seed, "
                          "--steps, --samples, --passes, --defaults, the sampler's, --frames, --msa-draw, --inputs-window, the inference options: "
                          "--save-distogram, --distogram-logits, --confidence-arrays, --lm-mask-rate, --lm-dropout, --msa-max-depth, "
                          "--msa-column-mask-rate); the rest "
                          "are the server's, given when it starts\n", f.c_str());
          return 1;
        }
      }
      if (badFlag) return 1;               // (the job fails; the server stays up)
      if (jobDefaults && !jobPasses) j.passes = RUN_DEFAULT_PASSES;
      if (!j.frames.empty() && !mt::framesDirReady(j.frames)) return 1;
      M.loadInput(input); loadChainNames(input);   // (the job's chain ids, which the output files name chains by: cpp/structure.h)
      int code = foldInput(j);
      M.unloadInput();
      return code;
    });
    exit(0);
  }
  if (waitInput) {          // the featuriser writes model.idx last, by a rename
    std::string idx = o.dir + "/model.idx", failed = o.dir + "/model.failed";
    const pid_t parent = getppid();
    bool dirSeen = false;
    while (access(idx.c_str(), R_OK) != 0) {
      if (access(failed.c_str(), F_OK) == 0) { fprintf(stderr, "ef2: the input's export failed\n"); return 1; }
      if (getppid() != parent) { fprintf(stderr, "ef2: its parent is gone while waiting for %s\n", o.dir.c_str()); return 1; }
      if (access(o.dir.c_str(), F_OK) == 0) dirSeen = true;
      else if (dirSeen && errno == ENOENT) { fprintf(stderr, "ef2: %s is gone\n", o.dir.c_str()); return 1; }
      usleep(1000);
    }
  }
  M.loadInput(o.dir); loadChainNames(o.dir);   // (the job's chain ids, which the output files name chains by: cpp/structure.h)
  printf("loaded in %.2f s\n", now() - tStart);
  int rc = foldInput(o);
  if (memoryReport()) printStats();
  if (DETACH && rc == 0) { printf("ef2: done\n"); fflush(stdout); fflush(stderr); fclose(stdout); }
  fflush(stdout);
  return rc;     // (to the caller: a standalone CIF --job publishes its output after the fold - colabfold-cuda #28)
}
}  // namespace

int main(int argc, char** argv) {
  lf::canonicalWeightsArgs(argc, argv);   // (--bundle=, --int8=, --fold-bundle=, ...: the old names, cpp/featurise/weights_dir.h)
  if (argc == 2 && !strcmp(argv[1], "--specs-name")) { printf("%s\n", specsName("ef2").c_str()); return 0; }
  for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--exact")) { refuseExact(); return 1; }   // (before a fetch or featurisation)
  if (argc < 2 || !strncmp(argv[1], "--", 2) || !strcmp(argv[1], "-h")) {
    int rc = lf::standalone::main("ef2", argc, argv, foldMain);
    for (int i = 1; i < argc; ++i)      // (cuda/ef2's: the inference options after the front end's help)
      if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { inferenceHelp(); break; }
    return rc;
  }
  return foldMain(argc, argv);
}
