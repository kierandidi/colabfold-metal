// cf-af2 on Metal: AlphaFold 2 (monomer and multimer checkpoints, models 1-5) natively over cpp/featurise's input,
// DeepMind's checkpoint as af3-any-model publishes it (alphafold2/<model>.<storage>.bin.zst) read through the weight walk.
//
//   cf-af2 <input dir> --weights=<dir> [--out=fold.pdb] [--recycles=N] [--tolerance=A]
//   [--raw-confidences] [--use-dropout [--seed=N]] [--relax]
//   cf-af2 --relax-pdb=<in.pdb> --out=<out.pdb>    (AlphaFold 2's amber relax alone, on any predicted PDB: relax.mm)
#include "af2.h"
#include "af2_weights.h"
#include "host.h"
#include "weights_dir.h"   // --weights=, and its old names rewritten
#include "standalone_api.h"
#include "af2_seed.h"   // (--seed=N for --use-dropout, parsed as cuda/af2 and the featuriser parse it)
#include "ptm.h"   // (cpp/featurise/ptm.h: AF3's chain-level scores, every port's definition)
#include "../cpp/structure.h"   // (chainNames: the job's chain ids)
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <tuple>

// a chain's PDB letter: the job's own id (cpp/structure.h chainNames) when every one of them is a single letter - a
// PDB record holds one character of chain, as cpp's template.pdb rule - else the page's (shared/af3/structure/pdb.js):
// upper case, lower case, then digits - 'A' + at most 25 wrote a 27th chain on as Z beside the 26th, and every reader
// merged them (as cuda/af2's pdbChain, 042f1442)
static inline char pdbChain(int k) {
  const std::vector<std::string>& names = chainNames();
  bool own = !names.empty();
  for (const auto& n : names) own &= n.size() == 1;
  if (own && k >= 0 && k < (int)names.size()) return names[k][0];
  static const char CHAINS[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  const int idx = ((k % 62) + 62) % 62;
  return CHAINS[idx];
}

extern const char* PORT_SOURCE;
namespace omm_relax { std::string relaxPdbText(const std::string& pdb, int maxOuter, int maxIterations, unsigned seed, std::string& summary); }
int relaxMain(int argc, char** argv);   // (relax.mm: cf-af2 --relax-pdb / --relax-check)

namespace {
const char* RESTYPE3[21] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU",
                            "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK"};
const char* ATOM37[37] = {"N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD", "CD1", "CD2",
                          "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3", "NE", "NE1", "NE2", "OE1",
                          "OE2", "CH2", "NH1", "NH2", "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT"};
double ms(double since) { return (now() - since) * 1e3; }
std::string FRAMES_DIR;
double TOLERANCE = 0;
// `--raw-confidences`: the PAE head's logits and the unrounded pLDDT/PAE/pTM beside the PDB, for a refolding
// oracle to reduce (cuda/rfd4p/src/oracle.h). Off by default: it is L x L x 64 floats on disk.
bool RAW_CONF = false;
// --save-embeddings: <stem>_single_embeddings.npy (L x 384) and _pair_embeddings.npy (L x L x 128), the last pass's
// single and pair as the structure module reads them (cuda/af2's); --embeddings-only: those and no structure
bool SAVE_EMBEDDINGS = false, EMBEDDINGS_ONLY = false;
bool SAVE_DISTOGRAM = false;   // --save-distogram: <stem>_distogram.npy, the head's probabilities, as cf-af3's
// --relax: AlphaFold 2's amber relax on the fold (cpp/relax: run_alphafold.py's settings), written beside it as
// <stem>_relaxed.pdb - on this GPU (relax.mm, relax_backend.h, relax.metal), as cuda/af2's
bool RELAX = false;

void appendMatrix2(std::string& j, const float* m, int L) {
  j.reserve(j.size() + (size_t)L * L * 7 + 16);
  j += "[";
  for (int i = 0; i < L; ++i) {
    j += i ? ",\n  [" : "[";
    for (int c = 0; c < L; ++c) {
      if (c) j += ", ";
      char b[32]; int n = snprintf(b, sizeof b, "%.2f", m[(size_t)i * L + c]); j.append(b, n);
    }
    j += "]";
  }
  j += "]";
}
// the early stop's measure (ColabFold's compute_tol): the RMS change of every C-alpha pair distance between two passes
double caPairChange(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>& mask, int L) {
  double sum = 0, weights = 0;
  for (int i = 0; i < L; ++i)
    for (int j = 0; j < L; ++j) {
      double w = (double)mask[i] * mask[j];
      if (w == 0) continue;
      double pa = 0, pb = 0;
      for (int x = 0; x < 3; ++x) {
        double da = a[((size_t)i * 37 + 1) * 3 + x] - a[((size_t)j * 37 + 1) * 3 + x];
        double db = b[((size_t)i * 37 + 1) * 3 + x] - b[((size_t)j * 37 + 1) * 3 + x];
        pa += da * da; pb += db * db;
      }
      double d = std::sqrt(pa) - std::sqrt(pb);
      sum += d * d * w; weights += w;
    }
  return std::sqrt(sum / weights + 1e-8);
}
std::vector<float> plddtOf(const float* logits, int L) {
  std::vector<float> out(L);
  for (int i = 0; i < L; ++i) {
    const float* l = logits + i * 50; float mx = -INFINITY; for (int b = 0; b < 50; ++b) mx = std::max(mx, l[b]);
    double s = 0, e = 0; for (int b = 0; b < 50; ++b) { double p = std::exp(l[b] - mx); s += p; e += p * (b + 0.5) * 2; }
    out[i] = (float)(e / s);
  }
  return out;
}
double meanPlddtOf(const std::vector<float>& plddt, const std::vector<float>& seqMask) {
  double sum = 0, w = 0;
  for (size_t i = 0; i < plddt.size(); ++i)
    if (seqMask[i] > 0.f) { sum += plddt[i] * seqMask[i]; w += seqMask[i]; }
  return w > 0 ? sum / w : 0.0;
}
double tmScore(const float* tm, int L, const std::vector<int>& asym, const std::vector<float>& seqMask, bool interface) {
  double best = 0;
  for (int i = 0; i < L; ++i) {
    if (seqMask[i] <= 0.f) continue;
    double sum = 0, n = 0;
    for (int j = 0; j < L; ++j) {
      if (interface && asym[i] == asym[j]) continue;
      double w = seqMask[j] > 0.f ? (double)seqMask[j] : 0.0;
      sum += tm[(size_t)i * L + j] * w;
      n += w;
    }
    if (n > 0) best = std::max(best, sum / (n + 1e-8));
  }
  return best;
}

static int firstLiveAsymOf(const std::vector<int>& asym, const std::vector<float>& seqMask) {
  bool found = false;
  int best = 0;
  for (size_t i = 0; i < asym.size(); ++i) {
    if (i < seqMask.size() && seqMask[i] <= 0.f) continue;
    if (!found || asym[i] < best) { best = asym[i]; found = true; }
  }
  return found ? best : (asym.empty() ? 0 : *std::min_element(asym.begin(), asym.end()));
}

std::string pdbText(const std::vector<float>& pos, const std::vector<float>& plddt, int L, const std::vector<int>& aatype,
                    const std::vector<int>& asym, const std::vector<int>& ri, const float* mask37,
                    const std::vector<float>& seqMask, const double* R = nullptr,
                    const double* centre = nullptr, const double* ref = nullptr) {
  int firstAsym = firstLiveAsymOf(asym, seqMask);
  std::string out; char line[128]; int serial = 1;
  for (int i = 0; i < L; ++i) {
    if (i < (int)seqMask.size() && seqMask[i] <= 0.f) continue;
    int aa = std::min(std::max(aatype[i], 0), 20);
    char chain = pdbChain(asym[i] - firstAsym);
    for (int a = 0; a < 37; ++a) {
      if (mask37[aa * 37 + a] == 0) continue;
      const float* p = &pos[((size_t)i * 37 + a) * 3];
      double q[3] = {p[0], p[1], p[2]};
      if (R) {
        double c[3] = {p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]};
        for (int d = 0; d < 3; ++d) q[d] = R[d * 3] * c[0] + R[d * 3 + 1] * c[1] + R[d * 3 + 2] * c[2] + ref[d];
      }
      snprintf(line, sizeof line, "ATOM  %5d %-4s %3s %c%4d    %8.3f%8.3f%8.3f%6.2f%6.2f           %c\n", serial++,
               strlen(ATOM37[a]) < 4 ? (std::string(" ") + ATOM37[a]).c_str() : ATOM37[a], RESTYPE3[aatype[i] > 19 ? 20 : aa],
               chain, ri[i] + 1, q[0], q[1], q[2], 1.0, plddt[i], ATOM37[a][0]);
      out += line;
    }
  }
  out += "END\n";
  return out;
}

// the fit check's factors (bytes at the peak per byte of the f32 pair, and of the f32 MSA and extra MSA together), measured
// on the M5 at 1044 residues - the multimer with four templates, the monomer with 512 + 1024 rows: 4.59 and 2.16 where the
// evoformer runs half - rounded up (the float evoformer, the control arm since removed, measured 4.14 over one pass).
// (Below ~600 residues the fold's fixed costs dominate and the estimate reads up to 10% under; it is the long folds it
// decides.)
static const double AF2_MSA_FACTOR = 2.2, AF2_PAIR_FACTOR = 4.7;
// --use-dropout: ColabFold's eval_dropout for the monomer (cuda/af2's, colabfold-cuda #40), off by default. --seed=N, else
// the prepared input's meta/dropout_seed (the featuriser's --use-dropout), else 0; fresh masks every pass
struct DropoutOptions {
  bool enabled = false;
  long long seed = -1;
  bool setSeed(const char* s) {
    if (lf::parseAf2DropoutSeed(s, seed)) return true;
    fprintf(stderr, "expected one --seed=N between 0 and 4294967295\n");
    return false;
  }
};
// a stack's masks, `blocks` of them (L x (4 pairC + msaC) bytes each), drawn by af2_dropout_draw
static DropMasks dropMasks(int L, int pairC, int msaC, int blocks) {
  DropMasks m; m.L = L; m.pairC = pairC; m.msaC = msaC; m.count = blocks;
  m.stride = (size_t)L * (4 * pairC + msaC);
  if (blocks > 0) m.data = allocT<unsigned char>(m.stride * blocks);
  return m;
}
static void drawDropMasks(const DropMasks& m, unsigned seed, int pass, unsigned stack) {
  if (m.data)
    run1d("af2_dropout_draw", m.stride / 4 * m.count, DropDrawArgs{m.data, seed, (uint)pass, stack, (uint)m.L, (uint)m.pairC,
                                                                     (uint)m.stride, (uint)m.count, 0});
}
int foldInput(const std::string& dir, const std::string& out, int recycles, DropoutOptions dropout = {}) {
  double t0 = now();
  Trunk t{};
  t.L = (int)M.meta("meta/tokens"); t.N = (int)M.meta("meta/msa_rows"); t.E = (int)M.meta("meta/extra_rows");
  t.opmFirst = M.meta("meta/opm_first", 0) != 0;
  int templates = (int)M.meta("meta/templates", 0);
  bool multimer = M.meta("meta/multimer", 0) != 0;
  bool monomerTemplates = !multimer && templates > 0 && M.has("w/evoformer/template_embedding/attention/query_w");
  if (!multimer && templates > 0 && !monomerTemplates)
    die("this checkpoint has no template embedder (models 3 to 5 are template-free): fold without --template");
  if ((multimer || monomerTemplates) && M.has("w/evoformer/template_single_embedding/weights")) t.T = templates;
  if (dropout.enabled && multimer) { fprintf(stderr, "--use-dropout is supported only for AF2 monomers\n"); return 1; }
  if (!dropout.enabled && dropout.seed >= 0) { fprintf(stderr, "--seed on prepared features requires --use-dropout\n"); return 1; }
  unsigned dropSeed = 0;
  if (dropout.enabled) {
    const double v = dropout.seed >= 0 ? (double)dropout.seed : M.meta("meta/dropout_seed", 0);
    if (!(v >= 0 && v <= 4294967295. && std::floor(v) == v)) { fprintf(stderr, "invalid meta/dropout_seed in prepared input\n"); return 1; }
    dropSeed = (unsigned)v;
  }
  int passes = (int)M.meta("meta/passes");
  if (recycles >= 0) passes = std::min(passes, recycles + 1);
  float positionScale = (float)M.meta("meta/position_scale");
  int L = t.L; size_t pairs = (size_t)L * L;
  // the fit check (core.h foldFits): what is held now - the weights and the input - and the f32 pair, MSA and extra MSA,
  // times factors measured at 522 and 1044 residues (metal/README.md)
  if (!foldFits("af2", (double)allocated() + AF2_PAIR_FACTOR * pairs * 128 * 4
                          + AF2_MSA_FACTOR * ((double)(t.N + t.T) * L * 256 * 4 + (double)t.E * L * 64 * 4))) return 1;
  float *prevRow = nullptr, *prevPos = nullptr, *single = nullptr;
  float *plddtLogits = nullptr, *paeD = nullptr, *tmD = nullptr;
  struct Af2FoldGuard {
    Trunk& t; float*& prevRow; float*& prevPos; float*& single;
    float*& plddtLogits; float*& paeD; float*& tmD;
    void reset() {
      mt::sync();
      for (float** p : {&t.msa, &t.extra, &t.pair, &t.pairMask, &t.msaMask, &t.extraMask,
                        &prevRow, &prevPos, &single, &plddtLogits, &paeD, &tmD})
        if (*p) { release(*p); *p = nullptr; }
      for (DropMasks* d : {&DROP_EXTRA, &DROP_MAIN, &DROP_TEMPLATE}) {
        if (d->data) release(d->data);
        *d = DropMasks{};
      }
      releaseScratch();
    }
    ~Af2FoldGuard() { reset(); }
  } foldGuard{t, prevRow, prevPos, single, plddtLogits, paeD, tmD};
  t.msa = allocT<float>((size_t)(t.N + t.T) * L * 256); t.extra = allocT<float>((size_t)std::max(t.E, 1) * L * 64);
  t.pair = allocT<float>(pairs * 128); t.pairMask = allocT<float>(pairs);
  t.msaMask = allocT<float>((size_t)(t.N + t.T) * L); t.extraMask = allocT<float>((size_t)std::max(t.E, 1) * L);
  prevRow = allocT<float>((size_t)L * 256);      // (the pair recycles in place: embed())
  prevPos = allocT<float>((size_t)L * 37 * 3);
  single = allocT<float>((size_t)L * 384);
  printf("AF2 %s: %d residues, %d MSA rows, %d extra, %d passes\n", multimer ? "multimer" : "monomer", L, t.N, t.E, passes);
  int extraBlocks = (int)dimW("evoformer/extra_msa_stack/msa_transition/transition1/weights", 0);
  int mainBlocks = (int)dimW("evoformer/evoformer_iteration/msa_transition/transition1/weights", 0);
  if (dropout.enabled) {      // (cuda/af2's three stacks: Extra 0, Main 1, Template 2 - the key's low bits)
    DROP_EXTRA = dropMasks(L, 128, 64, extraBlocks);
    DROP_MAIN = dropMasks(L, 128, 256, mainBlocks);
    const std::string PS = "evoformer/template_embedding/single_template_embedding/template_pair_stack/__layer_stack_no_state/";
    if (monomerTemplates) DROP_TEMPLATE = dropMasks(L, 64, 0, templates * (int)dimW(PS + "pair_transition/transition1/weights", 0));
    printf("dropout on: seed %u\n", dropSeed);
  }
  const bool distogram = M.has("w/distogram_head/half_logits/weights");
  if (SAVE_DISTOGRAM && !distogram) { fprintf(stderr, "--save-distogram: this checkpoint has no distogram head\n"); return 1; }
  std::vector<int> aatype(M.hostI("aatype"), M.hostI("aatype") + L), ri(M.hostI("residue_index"), M.hostI("residue_index") + L),
                   asym(M.hostI("asym_id"), M.hostI("asym_id") + L);
  std::vector<int> outRi = M.has("output_residue_index")
                               ? std::vector<int>(M.hostI("output_residue_index"), M.hostI("output_residue_index") + L)
                               : ri;
  std::vector<float> seqMask(M.hostF("seq_mask"), M.hostF("seq_mask") + L);
  const float* mask37 = M.hostF("c/atom37_mask");
  double seqSum = 0;
  int firstLiveAsym = 0; bool haveLive = false, chains = false;
  for (int i = 0; i < L; ++i) {
    if (seqMask[i] <= 0.f) continue;
    seqSum += seqMask[i];
    if (!haveLive) { firstLiveAsym = asym[i]; haveLive = true; }
    else chains |= asym[i] != firstLiveAsym;
  }
  int numRes = std::max(1, (int)std::lround(seqSum));
  float d0 = 1.24f * std::cbrt((float)std::max(numRes, 19) - 15.f) - 1.8f;
  StructureOut so{};
  plddtLogits = allocT<float>((size_t)L * 50);
  paeD = allocT<float>(pairs); tmD = allocT<float>(pairs);
  std::vector<float> previous37, lastPos;
  std::vector<double> passRef; double passCentre[3] = {};
  int ran = passes; double converged = -1;
  double tf = now();
  for (int pass = 0; pass < passes; ++pass) {
    const double passStart = now();
    if (pass == 0 && profiling()) profileStart();
    // the last pass's structure module and heads given back (the recycled state is copied out of them): kept, their
    // slots stayed grown to their sizes and the next evoformer's buffers landed in them - 1044 residues 3.31 -> 2.76 GB
    size_t mn = (size_t)(t.N + t.T) * L * 256, en = (size_t)std::max(t.E, 1) * L * 64;
    const bool reclaim = (mn + pairs * 128 + en) * 4 >= (64u << 20) || memoryReport();
    if (pass > 0 && reclaim) releaseScratch({"sm.", "head."});
    drawDropMasks(DROP_EXTRA, dropSeed, pass, 0);
    drawDropMasks(DROP_MAIN, dropSeed, pass, 1);
    drawDropMasks(DROP_TEMPLATE, dropSeed, pass, 2);
#ifdef AF2_DROPOUT_TEST
    // (a TEST BUILD's only - LOCALFOLD_METAL_OPT="-O2 -DAF2_DROPOUT_TEST" bash build.sh af2 - as cuda/af2's
    // dropout_test.cuh: AF2_TEST_MASKS=<dir> folds with a reference's own masks, <dir>/masks-<pass>.bin, the extra,
    // main and template stacks' blocks in this layout, as colabfold-cuda's af2/dropout_oracle.py saves ColabFold's
    // draws. A shipped binary reads no environment variable.)
    if (const char* dir = dropout.enabled ? getenv("AF2_TEST_MASKS") : nullptr) {
      std::ifstream f(std::string(dir) + "/masks-" + std::to_string(pass) + ".bin", std::ios::binary);
      std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      size_t at = 0;
      for (DropMasks* m : {&DROP_EXTRA, &DROP_MAIN, &DROP_TEMPLATE}) {
        const size_t n = m->stride * m->count;
        if (n && at + n <= raw.size()) upload(m->data, raw.data() + at, n);
        at += n;
      }
      if (at != raw.size()) die("%s/masks-%d.bin: %zu bytes, this fold's masks %zu", dir, pass, raw.size(), at);
      printf("dropout: pass %d's masks from %s\n", pass, dir);
    }
#endif
    embed(t, pass, prevRow, prevPos);
    if (multimer) templateEmbedding(t.pair, t.pairMask, L);
    else if (monomerTemplates) templateEmbeddingMonomer(t.pair, t.pairMask, L, templates);
    if (t.T > 0) templateRows(L, t.T, multimer, t.msa + (size_t)t.N * L * 256, t.msaMask + (size_t)t.N * L);
    // The evoformer over half activations: its residual updates are GEMMs that read and write the MSA and the pair, and
    // half moves half the bytes. Every residual is summed in float and rounded once, every norm reads the half values.
    // The heads read the pair and the MSA's first row back in float. (Seen: the MSA to ~500, the pair to ~1300, half's
    // limit 65504.) The float MSA, extra MSA and pair given back while the half ones are in use - made again once the
    // blocks' scratch is: the embedder writes every row of the MSAs again
    t.h.msa = scratch<half>("evo.msa", mn); toHalf(t.msa, t.h.msa, mn);
    t.h.pair = scratch<half>("evo.pair", pairs * 128); toHalf(t.pair, t.h.pair, pairs * 128);
    if (extraBlocks && t.E) { t.h.extra = scratch<half>("evo.extra", en); toHalf(t.extra, t.h.extra, en); }
    if (reclaim) for (float** p : {&t.msa, &t.pair, &t.extra}) { release(*p); *p = nullptr; }
    for (int b = 0; b < extraBlocks; ++b) {
      std::string nextNorm = t.opmFirst ? "" : (b + 1 < extraBlocks
        ? "evoformer/extra_msa_stack/msa_row_attention_with_pair_bias/feat_2d_norm"
        : (mainBlocks > 0 ? "evoformer/evoformer_iteration/msa_row_attention_with_pair_bias/feat_2d_norm" : ""));
      evoformerBlock(t, true, b, nextNorm, b + 1 < extraBlocks ? b + 1 : 0);
    }
    for (int b = 0; b < mainBlocks; ++b) {
      std::string nextNorm = (!t.opmFirst && b + 1 < mainBlocks)
        ? "evoformer/evoformer_iteration/msa_row_attention_with_pair_bias/feat_2d_norm"
        : "";
      evoformerBlock(t, false, b, nextNorm, b + 1 < mainBlocks ? b + 1 : -1);
    }
    if (reclaim) {
      releaseScratch({"att.", "bias.", "col.", "row.", "gcol.", "ln.", "opm.", "tri.", "tr."});
      t.msa = allocT<float>(mn); t.pair = allocT<float>(pairs * 128); t.extra = allocT<float>(en);
    }
    toFloat(t.h.msa, t.msa, (size_t)L * 256);       // (the first row: the single and the recycled row read it)
    toFloat(t.h.pair, t.pair, pairs * 128);
    linearB(t.h.msa, "evoformer/single_activations", -1, single, L, 256, 384);
    t.h = {};
    if (reclaim) releaseScratch({"evo."});
    if (SAVE_EMBEDDINGS && pass + 1 == passes) {
      const std::string stem = out.size() > 4 && (out.substr(out.size() - 4) == ".pdb" || out.substr(out.size() - 4) == ".cif")
        ? out.substr(0, out.size() - 4) : out;
      for (auto [name, p, shape] : {std::tuple{stem + "_single_embeddings.npy", (const float*)single, std::vector<size_t>{(size_t)L, 384}},
                                    std::tuple{stem + "_pair_embeddings.npy", (const float*)t.pair, std::vector<size_t>{(size_t)L, (size_t)L, 128}}}) {
        size_t count = 1; for (size_t d : shape) count *= d;
        std::vector<float> v = download(p, count);
        FILE* f = openNpy(name, shape);
        if (fwrite(v.data(), sizeof(float), v.size(), f) != v.size()) die("cannot write %s", name.c_str());
        closeNpy(f, name);
      }
      if (EMBEDDINGS_ONLY) {
        printf("embeddings: %s_single_embeddings.npy, %s_pair_embeddings.npy (%.1f ms)\n", stem.c_str(), stem.c_str(), ms(passStart));
        return 0;
      }
    }
    so = structureModule(single, t.pair, L, positionScale);
    // the recycled state: the evoformer's first MSA row and pair, the final atom37 positions
    copy(prevRow, t.msa, (size_t)L * 256 * 4);
    copy(prevPos, so.pos37, (size_t)L * 37 * 3 * 4);
    // the heads, on this pass's representations
    const std::string PL = "predicted_lddt_head/";
    half* a = scratch<half>("head.a", (size_t)L * 384); half* h1 = scratch<half>("head.h1", (size_t)L * 128);
    half* h2 = scratch<half>("head.h2", (size_t)L * 128);
    layerNormW(so.act, a, L, 384, PL + "input_layer_norm");
    linearB(a, PL + "act_0", -1, h1, L, 384, 128, true);
    linearB(h1, PL + "act_1", -1, h2, L, 128, 128, true);
    linearB(h2, PL + "logits", -1, plddtLogits, L, 128, 50);
    float* paeLogits = scratch<float>("head.pae", pairs * 64);
    linearB(t.pair, "predicted_aligned_error_head/logits", -1, paeLogits, pairs, 128, 64);
    run1d("af2_pae_tm", pairs, PaeTmArgs{paeLogits, paeD, tmD, pairs, d0, 0});
    if (pass == 0 && profiling()) profileReport("pass 0", 30);
    // this pass's line (and its files, with --frames)
    std::vector<float> pos = download(so.pos37, (size_t)L * 37 * 3);
    std::vector<float> plddt = plddtOf(download(plddtLogits, (size_t)L * 50).data(), L);
    std::vector<float> tm = download(tmD, pairs);
    double mean = meanPlddtOf(plddt, seqMask);
    double ptm = tmScore(tm.data(), L, asym, seqMask, false), iptm = chains ? tmScore(tm.data(), L, asym, seqMask, true) : -1;
    char said[200];
    int n = snprintf(said, sizeof said, "  pass %d/%d: mean pLDDT %.2f  pTM %.4f", pass + 1, passes, mean, ptm);
    if (iptm >= 0) n += snprintf(said + n, sizeof said - n, "  ipTM %.4f", iptm);
    if (!lastPos.empty()) n += snprintf(said + n, sizeof said - n, "  moved %.2f A", caPairChange(lastPos, pos, seqMask, L));
    snprintf(said + n, sizeof said - n, "  %.1f ms", ms(passStart));      // (the pass's own time: the dev report reads it)
    printf("%s\n", said); fflush(stdout);
    if (!FRAMES_DIR.empty()) {
      char tag[32]; snprintf(tag, sizeof tag, "%02d-of-%02d", pass, passes);
      std::string base = FRAMES_DIR + "/", id = tag;
      std::vector<double> pts; double c[3] = {};
      for (int i = 0; i < L; ++i) {
        if (seqMask[i] <= 0.f) continue;
        int aa = std::min(std::max(aatype[i], 0), 20);
        for (int q = 0; q < 37; ++q) if (mask37[aa * 37 + q] != 0) for (int d = 0; d < 3; ++d) pts.push_back(pos[((size_t)i * 37 + q) * 3 + d]);
      }
      size_t na = pts.size() / 3;
      if (na > 0) {
        for (size_t k = 0; k < na; ++k) for (int d = 0; d < 3; ++d) c[d] += pts[k * 3 + d] / na;
        for (size_t k = 0; k < na; ++k) for (int d = 0; d < 3; ++d) pts[k * 3 + d] -= c[d];
      }
      if (passRef.empty()) { passRef = pts; for (int d = 0; d < 3; ++d) passCentre[d] = c[d]; }
      double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      if (na > 0 && passRef.size() == pts.size()) bestRotation(pts, passRef, R);
      std::vector<float> pae = download(paeD, pairs);
      std::vector<unsigned char> pae8(pairs);
      for (size_t k = 0; k < pairs; ++k) pae8[k] = (unsigned char)std::min(255.f, std::max(0.f, std::round(pae[k] / 0.125f)));
      writeWhole(base + "pae-" + id + ".u8", pae8.data(), pairs);
      if (distogram) {
        float* dh = scratch<float>("head.dgramHalf", pairs * 64); float* dg = scratch<float>("head.dgram", pairs * 64);
        float* cp = scratch<float>("head.contact", pairs);
        linearB(t.pair, "distogram_head/half_logits", -1, dh, pairs, 128, 64);
        run1d("af2_symmetrise", pairs * 16, SymmetriseArgs{dh, dg, (uint)L, 64});
        run1d("af2_contact8", pairs, Contact8Args{dg, cp, pairs});
        std::vector<float> ch = download(cp, pairs);
        std::vector<unsigned char> c8(pairs);
        for (size_t k = 0; k < pairs; ++k) c8[k] = (unsigned char)std::min(255.f, std::max(0.f, std::round(ch[k] * 255.f)));
        writeWhole(base + "contacts-" + id + ".u8", c8.data(), pairs);
      }
      std::string js = "{\"meanPlddt\": " + std::to_string(mean) + ", \"ptm\": " + std::to_string(ptm)
                       + (iptm >= 0 ? ", \"iptm\": " + std::to_string(iptm) : std::string()) + ", \"plddt\": [";
      for (int i = 0; i < L; ++i) { char v[16]; snprintf(v, sizeof v, "%s%.2f", i ? ", " : "", plddt[i]); js += v; }
      js += "]}\n";
      writeWhole(base + "pass-" + id + ".json", js.data(), js.size());
      std::string text = pdbText(pos, plddt, L, aatype, asym, outRi, mask37, seqMask, R, c, passCentre);
      writeWhole(base + "pass-" + id + ".pdb", text.data(), text.size());     // (last: a reader keys on it)
    }
    lastPos = pos;
    if (TOLERANCE > 0) {           // the early stop
      if (!previous37.empty() && pass > 0) {
        double change = caPairChange(previous37, pos, seqMask, L);
        if (change < TOLERANCE) { converged = change; ran = pass + 1; previous37 = pos; break; }
      }
      previous37 = pos;
    }
  }
  double foldMs = ms(tf);
  // the final pass's results
  std::vector<float> plddt = plddtOf(download(plddtLogits, (size_t)L * 50).data(), L);
  std::vector<float> pae = download(paeD, pairs), tm = download(tmD, pairs);
  float ptm = (float)tmScore(tm.data(), L, asym, seqMask, false), iptm = chains ? (float)tmScore(tm.data(), L, asym, seqMask, true) : NAN;
  double mean = meanPlddtOf(plddt, seqMask);
  std::vector<float> pos = download(so.pos37, (size_t)L * 37 * 3);
  std::string text = pdbText(pos, plddt, L, aatype, asym, outRi, mask37, seqMask);
  writeWhole(out, text.data(), text.size());
  // the chain-level scores as AlphaFold 3 defines them (ptm.h), as cuda/af2 writes them: its INTERFACE term (d0 from
  // the pair's own chains), every AF2 token a residue and so an anchor. One chain's interface d0 is every token's, so
  // its chain pTM is the pTM; a complex takes the term on the host off the last pass's logits (unified memory), as
  // ef2/ does - re-projected, for --raw-confidences' reason below
  const ptm::Layout chainLayout = ptm::layout(asym.data(), seqMask.data(), L);
  const int nc = chainLayout.nc();
  ptm::Chains chainScores;
  if (nc == 1) chainScores = {{(double)ptm}, {(double)ptm}, {(double)NAN}};
  else if (nc > 1) {
    float* pl = scratch<float>("head.paeChains", pairs * 64);
    linearB(t.pair, "predicted_aligned_error_head/logits", -1, pl, pairs, 128, 64);
    const std::vector<float> lg = download(pl, pairs * 64);
    std::vector<float> centres(64); for (int b = 0; b < 64; ++b) centres[b] = b * 0.5f + 0.25f;   // (af2_pae_tm's bins)
    const std::vector<float> term = ptm::interfaceTerm(lg.data(), L, 64, chainLayout, ptm::tables(chainLayout, centres.data(), 64));
    chainScores = ptm::chainScores(term.data(), L, chainLayout, nullptr);
  }
  // 🔴 `--raw-confidences`: THE CONFIDENCES AT FULL PRECISION, WHICH A REFOLDING ORACLE READS AND THE ROUNDED
  // ONES CANNOT STAND IN FOR. Upstream's AF2 oracle reduces the PAE head's 64 logits a pair per chain and per
  // chain pair (cuda/rfd4p/src/oracle.h reads `<stem>_raw_confidences.json` and `<stem>_pae_logits.f32`), where
  // the files beside them carry the expected PAE quantised to a byte and the pLDDTs to two decimals - fine for
  // a viewer and not for a score. cuda/af2 has had this flag; rfd4p's `--refold=af2` refused by name for
  // the want of it, which is the only reason it is here.
  // The logits are re-projected rather than kept from the pass loop: that buffer is `scratch`, named and reused,
  // and reading it after the loop would be trusting that nothing else asked for the same name.
  if (RAW_CONF) {
    const std::string stem = out.size() > 4 && out.compare(out.size() - 4, 4, ".pdb") == 0
                                 ? out.substr(0, out.size() - 4) : out;
    float* pl = scratch<float>("head.paeRaw", pairs * 64);
    linearB(t.pair, "predicted_aligned_error_head/logits", -1, pl, pairs, 128, 64);
    mt::sync();
    const std::vector<float> logits = download(pl, pairs * 64);
    writeWhole(stem + "_pae_logits.f32", logits.data(), logits.size() * 4);
    std::string j = "{\"plddt\": [";
    char b[48];
    for (int i = 0; i < L; ++i) { snprintf(b, sizeof b, "%s%.9g", i ? ", " : "", plddt[i]); j += b; }
    j += "], \"pae\": [";
    for (size_t k = 0; k < pairs; ++k) { snprintf(b, sizeof b, "%s%.9g", k ? ", " : "", pae[k]); j += b; }
    snprintf(b, sizeof b, "%.9g", ptm);
    j += "], \"ptm\": " + std::string(b) + ", \"iptm\": ";
    snprintf(b, sizeof b, "%.9g", iptm);
    j += (std::isfinite(iptm) ? std::string(b) : std::string("null")) + "}\n";
    writeWhole(stem + "_raw_confidences.json", j.data(), j.size());
  }
  // the confidence files (AlphaFold 3's layout): atom pLDDTs in the PDB's order, the expected PAE, the contact map where
  // the weights carry the distogram head, the token layout; the summary
  {
    std::string stem = out.size() > 4 && out.substr(out.size() - 4) == ".pdb" ? out.substr(0, out.size() - 4) : out;
    int firstAsym = firstLiveAsymOf(asym, seqMask);
    auto chainId = [&](int i) { return pdbChain(asym[i] - firstAsym); };
    std::vector<float> contact;
    if (distogram) {
      float* dh = scratch<float>("head.dgramHalf", pairs * 64); float* dg = scratch<float>("head.dgram", pairs * 64);
      float* cp = scratch<float>("head.contact", pairs);
      linearB(t.pair, "distogram_head/half_logits", -1, dh, pairs, 128, 64);
      run1d("af2_symmetrise", pairs * 16, SymmetriseArgs{dh, dg, (uint)L, 64});
      run1d("af2_contact8", pairs, Contact8Args{dg, cp, pairs});
      contact = download(cp, pairs);
      if (SAVE_DISTOGRAM && out != "/dev/null") {   // (L x L x 64, the softmax over the bins: cuda/af2's writeConfidences)
        std::vector<float> p = download(dg, pairs * 64);
        softmaxRows(p.data(), pairs, 64);
        const std::string path = stem + "_distogram.npy";
        FILE* f = openNpy(path, {(size_t)L, (size_t)L, (size_t)64});
        if (fwrite(p.data(), sizeof(float), p.size(), f) != p.size()) die("cannot write %s", path.c_str());
        closeNpy(f, path);
      }
    }
    std::string j = "{\"atom_chain_ids\": [", values;
    bool firstAtom = true;
    for (int i = 0; i < L; ++i) {
      if (seqMask[i] <= 0.f) continue;
      int aa = std::min(std::max(aatype[i], 0), 20);
      for (int a = 0; a < 37; ++a) {
        if (mask37[aa * 37 + a] == 0) continue;
        char v[24]; snprintf(v, sizeof v, "%.2f", plddt[i]);
        j += std::string(firstAtom ? "\"" : ", \"") + chainId(i) + "\"";
        values += std::string(firstAtom ? "" : ", ") + v;
        firstAtom = false;
      }
    }
    j += "],\n \"atom_plddts\": [" + values + "],\n";
    if (!contact.empty()) { j += " \"contact_probs\": "; appendMatrix2(j, contact.data(), L); j += ",\n"; }
    j += " \"pae\": "; appendMatrix2(j, pae.data(), L);
    j += ",\n \"token_chain_ids\": [";
    for (int i = 0; i < L; ++i) { j += i ? ", \"" : "\""; j += chainId(i); j += "\""; }
    j += "],\n \"token_res_ids\": [";
    for (int i = 0; i < L; ++i) { j += i ? ", " : ""; j += std::to_string(outRi[i] + 1); }
    j += "]}\n";
    writeWhole(stem + "_confidences.json", j.data(), j.size());
    // the summary, in cuda/af2's layout: chain_ptm, chain_iptm (a complex), chain_pair_iptm, chain_pair_pae_min and
    // chain_plddt, each in chain order, then the global three
    auto num = [](double v) { char b[32]; if (std::isfinite(v)) snprintf(b, sizeof b, "%.4f", v); else snprintf(b, sizeof b, "null"); return std::string(b); };
    auto list = [&](const char* key, const std::vector<double>& v) {
      std::string r = std::string("\"") + key + "\": [";
      for (size_t a = 0; a < v.size(); ++a) r += (a ? ", " : "") + num(v[a]);
      return r + "], ";
    };
    auto square = [&](const char* key, const std::vector<double>& m) {
      std::string r = std::string("\"") + key + "\": [";
      for (int a = 0; a < nc; ++a) {
        r += a ? ", [" : "[";
        for (int b = 0; b < nc; ++b) r += (b ? ", " : "") + num(m[(size_t)a * nc + b]);
        r += "]";
      }
      return r + "], ";
    };
    std::vector<double> paeMin((size_t)nc * nc, INFINITY), chainPlddt(nc, 0), count(nc, 0);
    for (int i = 0; i < L; ++i) {
      if (seqMask[i] <= 0.f || chainLayout.of[i] < 0) continue;
      chainPlddt[chainLayout.of[i]] += plddt[i] * seqMask[i]; count[chainLayout.of[i]] += seqMask[i];
      for (int j = 0; j < L; ++j) {
        if (seqMask[j] <= 0.f || chainLayout.of[j] < 0) continue;
        double& m = paeMin[(size_t)chainLayout.of[i] * nc + chainLayout.of[j]];
        m = std::min(m, (double)pae[(size_t)i * L + j]);
      }
    }
    for (int a = 0; a < nc; ++a) chainPlddt[a] = count[a] > 0 ? chainPlddt[a] / count[a] : NAN;
    std::string sj = "{" + list("chain_ptm", chainScores.ptm) + (nc > 1 ? list("chain_iptm", chainScores.iptm) : "")
                     + square("chain_pair_iptm", chainScores.pair) + square("chain_pair_pae_min", paeMin)
                     + list("chain_plddt", chainPlddt);
    char s[160];
    snprintf(s, sizeof s, "\"ptm\": %.4f, \"iptm\": %s, \"mean_plddt\": %.2f}\n", ptm,
             std::isfinite(iptm) ? std::to_string(iptm).c_str() : "null", mean);
    sj += s;
    writeWhole(stem + "_summary_confidences.json", sj.data(), sj.size());
  }
  printf("mean pLDDT %.2f  pTM %.4f", mean, ptm);
  if (chains) printf("  ipTM %.4f", iptm);
  printf("  -> %s  (%d passes, %.1f ms)\n", out.c_str(), ran, foldMs);
  if (converged >= 0) printf("converged at %.2f A after %d passes\n", converged, ran);
  (void)t0;
  foldGuard.reset();
  if (RELAX) {   // (after the fold's buffers are given back: the relax allocates its own)
    if (*std::max_element(aatype.begin(), aatype.end()) > 19) { fprintf(stderr, "Error: --relax takes the 20 standard residues: an X has no atoms\n"); return 1; }
    const double r0 = now();
    std::string summary; const std::string relaxed = omm_relax::relaxPdbText(text, 3, 0, 0, summary);
    const std::string stem = out.size() > 4 && out.substr(out.size() - 4) == ".pdb" ? out.substr(0, out.size() - 4) : out;
    writeWhole(stem + "_relaxed.pdb", relaxed.data(), relaxed.size());
    printf("relaxed: %s  -> %s_relaxed.pdb  (%.0f ms)\n", summary.c_str(), stem.c_str(), ms(r0));
  }
  return 0;
}


bool DETACH = false;
int foldMain(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: cf-af2 <input dir> --weights=<dir> [--out=fold.pdb] [--recycles=N] [--use-dropout [--seed=N]]\n"); return 1; }
  std::string bundleDir, out = "fold.pdb", serveDir;
  DropoutOptions dropout;
  int recycles = -1; bool waitInput = false, profile = false;
  for (int i = 2; i < argc; ++i) {
    const char* a = argv[i];
    if (!strncmp(a, "--weights=", 10)) bundleDir = a + 10;   // af3-any-model's alphafold2/<model>
    else if (!strncmp(a, "--out=", 6)) out = a + 6;
    else if (!strncmp(a, "--recycles=", 11)) { if (!parseStrictInt("--recycles", a + 11, 0, 1000, recycles)) return 1; }
    else if (!strncmp(a, "--tolerance=", 12)) { if (!parseStrictDouble("--tolerance", a + 12, 0.0, true, TOLERANCE)) return 1; }
    else if (!strncmp(a, "--frames=", 9)) FRAMES_DIR = a + 9;
    else if (!strncmp(a, "--serve=", 8)) serveDir = a + 8;
    else if (!strncmp(a, "--wait-input", 12)) waitInput = true;
    else if (!strcmp(a, "--detach-output")) DETACH = true;
    else if (!strcmp(a, "--raw-confidences")) RAW_CONF = true;
    else if (!strcmp(a, "--save-distogram")) SAVE_DISTOGRAM = true;
    else if (!strcmp(a, "--relax")) RELAX = true;
    else if (!strcmp(a, "--save-embeddings")) SAVE_EMBEDDINGS = true;
    else if (!strcmp(a, "--embeddings-only")) SAVE_EMBEDDINGS = EMBEDDINGS_ONLY = true;
    else if (!strcmp(a, "--use-dropout")) dropout.enabled = true;
    else if (!strncmp(a, "--seed=", 7)) { if (!dropout.setSeed(a + 7)) return 1; }
    else if (!strcmp(a, "--profile")) profile = true;
    else if (!strcmp(a, "--fast") || !strncmp(a, "--warm=", 7)) {}     // (--fast: the only path this port has)
    else if (!strcmp(a, "--exact")) {
      fprintf(stderr, "Error: --exact: af2 on Metal has one precision path (half storage, float32 accumulation)\n");
      return 1;
    }
    else if (!strcmp(a, "--no-fp8")) {}                    // (Apple GPUs have no FP8: nothing to turn off)
    else if (!strcmp(a, "--mem")) setMemoryReport(true);
    else if (!strcmp(a, "--stages")) { fprintf(stderr, "Error: --stages: af2 on Metal has no stage timer (--profile times each kernel)\n"); return 1; }
    else { fprintf(stderr, "unknown flag %s\n", a); return 1; }
  }
  if (SAVE_EMBEDDINGS && (TOLERANCE > 0 || !serveDir.empty() || !FRAMES_DIR.empty() || out == "/dev/null")) {
    fprintf(stderr, "embedding export requires one local job with fixed passes and an output prefix\n");    // (cuda/af2's)
    return 1;
  }
  if (bundleDir.empty()) { fprintf(stderr, "--weights=<dir>: a directory holding af3-any-model's alphafold2/<model>*.bin.zst\n"); return 1; }
  if (lf::isFloat32ExportOrExit(bundleDir)) { fprintf(stderr, "%s is a float32 export: Metal reads af3-any-model's checkpoint\n", bundleDir.c_str()); return 1; }
  if (profile) setProfiling(true);
  double tStart = now();
  setSource("af2", PORT_SOURCE);
  {   // af3-any-model's alphafold2/<model>.bin.zst - DeepMind's arrays as published - through the weight walk
      // (cpp/featurise/af2_weights.h's af2BlobWeightLines; the residue tables come from the walk itself)
    lf::weights::Shapes S; S.shape = Model::bundleShapes(bundleDir);
    std::vector<std::string> lines = lf::weights::af2BlobWeightLines(S);
    // the Evoformer's, the templates', the structure module's and the heads' matrices decoded straight to float16
    M.loadBundleWalk(bundleDir, lines, [](const std::string& n, size_t) {
      auto ends = [&](const char* s) { size_t l = strlen(s); return n.size() >= l && !n.compare(n.size() - l, l, s); };
      if (!ends("/weights") && !ends("_w")) return false;
      if (ends("embedding2d/weights")) return false;
      if (n.find("template_pair_embedding_") != std::string::npos && !ends("template_pair_embedding_8/weights")) return false;
      return true;
    });
    prepareWeights();
  }
  // the fold's families of scratch (core.h shareScratch): a block's modules - its attentions (the pair bias and the MSA
  // norms with them), triangle multiplications, outer product and transitions, one after another - the norms one module
  // emits for the next and the evoformer's half copies around them all, the template stacks around the modules they run,
  // the embedder, the structure module and the heads that read its outputs. Held per family a pass's template stage sat
  // beside the last pass's evoformer and structure module: 1044 residues (multimer, four templates) 8.88 GB
  shareScratch({{"att.", "att"}, {"bias.", "att"}, {"row.", "att"}, {"col.", "att"}, {"gcol.", "att"}, {"tri.", "tri"},
                {"opm.", "opm"}, {"tr.", "tr"}, {"ln.", "ln"}, {"evo.", "evo"}, {"tmpl.", "tmpl"}, {"mtmpl.", "mtmpl"},
                {"trow.", "trow"}, {"emb.", "emb"}, {"sm.", "sm"}, {"head.", "head"}},
               {{"ln", "att"}, {"ln", "tri"}, {"ln", "opm"}, {"ln", "tr"},
                {"evo", "att"}, {"evo", "tri"}, {"evo", "opm"}, {"evo", "tr"}, {"evo", "ln"},
                {"tmpl", "att"}, {"tmpl", "tri"}, {"tmpl", "tr"}, {"tmpl", "ln"},
                {"mtmpl", "att"}, {"mtmpl", "tri"}, {"mtmpl", "tr"}, {"mtmpl", "ln"}, {"sm", "head"}});
  if (!serveDir.empty()) {
    // (the server's own settings, every job's start: a job refused part-way through its flags leaves none behind)
    const double tol0 = TOLERANCE; const bool saveDistogram0 = SAVE_DISTOGRAM, raw0 = RAW_CONF, relax0 = RELAX;
    serveJobs("af2", serveDir, [&](const std::string& input, const std::vector<std::string>& flags) {
      std::string jobOut = "fold.pdb"; int jobRecycles = -1; FRAMES_DIR.clear();
      TOLERANCE = tol0; SAVE_DISTOGRAM = saveDistogram0; RAW_CONF = raw0; RELAX = relax0;
      DropoutOptions jobDropout{dropout.enabled};
      for (auto& f : flags) {
        if (!f.compare(0, 6, "--out=")) jobOut = f.substr(6);
        else if (!f.compare(0, 11, "--recycles=")) { if (!parseStrictInt("--recycles", f.c_str() + 11, 0, 1000, jobRecycles)) return 1; }
        else if (!f.compare(0, 12, "--tolerance=")) { if (!parseStrictDouble("--tolerance", f.c_str() + 12, 0.0, true, TOLERANCE)) return 1; }
        else if (!f.compare(0, 9, "--frames=")) FRAMES_DIR = f.substr(9);
        else if (f == "--save-distogram") SAVE_DISTOGRAM = true;
        else if (f == "--use-dropout") jobDropout.enabled = true;
        else if (!f.compare(0, 7, "--seed=")) { if (!jobDropout.setSeed(f.c_str() + 7)) return 1; }
        else if (f == "--raw-confidences") RAW_CONF = true;
        else if (f == "--relax") RELAX = true;
        else if (f == "--fast") {}         // (the only path this port has)
        else {     // 🔴 refused by name: a flag this loop did not know folded as though it were not there (as cuda/af2)
          fprintf(stderr, "%s: not a flag a served fold takes - a job sets the fold's own settings (--out, --recycles, "
                          "--tolerance, --frames, --save-distogram, --raw-confidences, --relax, --use-dropout, --seed); the rest are "
                          "the server's, given when it starts\n", f.c_str());
          return 1;
        }
      }
      // (a server's --seed is the default for the jobs that ask for dropout; a job's own still needs it)
      if (jobDropout.enabled && jobDropout.seed < 0) jobDropout.seed = dropout.seed;
      struct JobCleanup {
        double t0; bool d0, r0, x0;
        ~JobCleanup() { M.unloadInput(); TOLERANCE = t0; SAVE_DISTOGRAM = d0; RAW_CONF = r0; RELAX = x0; }
      } cleanup{tol0, saveDistogram0, raw0, relax0};
      M.loadInput(input); loadChainNames(input);   // (the job's chain ids, which the output files name chains by: cpp/structure.h)
      return foldInput(input, jobOut, jobRecycles, jobDropout);
    });
    exit(0);
  }
  if (waitInput) {
    std::string idx = std::string(argv[1]) + "/model.idx", failed = std::string(argv[1]) + "/model.failed";
    while (access(idx.c_str(), R_OK) != 0) {
      if (access(failed.c_str(), F_OK) == 0) { fprintf(stderr, "af2: the input's export failed\n"); return 1; }
      usleep(1000);
    }
  }
  M.loadInput(argv[1]); loadChainNames(argv[1]);   // (the job's chain ids, which the output files name chains by: cpp/structure.h)
  printf("loaded in %.2f s\n", now() - tStart);
  int rc = foldInput(argv[1], out, recycles, dropout);
  if (memoryReport()) {
    mt::sync();
    printf("memory: weights %.0f MB, allocated %.0f MB now, peak %.0f MB (%.0f with released buffers in flight)\n",
           M.weightBytes() / 1e6, allocated() / 1e6, peakAllocated() / 1e6, peakLive() / 1e6);
    printStats();
  }
  if (DETACH && rc == 0) { printf("af2: done\n"); fflush(stdout); fflush(stderr); fclose(stdout); }
  fflush(stdout);
  return rc;     // (to the caller: a standalone CIF --job publishes its output after the fold - colabfold-cuda #28)
}
}  // namespace

int main(int argc, char** argv) {
  lf::canonicalWeightsArgs(argc, argv);   // (--bundle=, --int8=, --fold-bundle=, ...: the old names, cpp/featurise/weights_dir.h)
  lf::standalone::AF2_DROPOUT = true;     // (--use-dropout: this port has it)
  if (argc == 2 && !strcmp(argv[1], "--specs-name")) { printf("%s\n", specsName("af2").c_str()); return 0; }
  if (argc >= 2 && (!strncmp(argv[1], "--relax-pdb=", 12) || !strncmp(argv[1], "--relax-check=", 14))) return relaxMain(argc, argv);
  if (argc < 2 || !strncmp(argv[1], "--", 2) || !strcmp(argv[1], "-h")) return lf::standalone::main("af2", argc, argv, foldMain);
  return foldMain(argc, argv);
}
