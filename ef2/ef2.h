// Native ESMFold2 on Metal: the stages' declarations (ef2/*.mm). cuda/ef2 is the reading - the same stages
// and arithmetic, here on core/: weights decoded to float16 where they are large (the confidence head's own
// projections stay float32), activations float32 between the f16 GEMMs.
#pragma once
#include "core.h"
#include "kernels.h"
#include "host.h"
#include "model.h"
#include <string>
#include <functional>
#include <vector>

using namespace mt;

// the folding bundle's tensors ("f/...") as float32 / float16, the input's as they are named
inline const float* F(const std::string& n) { return M.f("f/" + n); }
inline const half* Fh(const std::string& n) { return M.h("f/" + n); }
inline const float* In(const std::string& n) { return M.f(n); }
inline const int* Ii(const std::string& n) { return M.i(n); }
inline int dimOf(const std::string& n, int k) { return (int)M.dim(n, k); }

// Y = X W for a named weight, X float32: in half (X rounded as it is staged) where the weight is held as float16 or
// `halfAlways`, float otherwise. beta: + beta Y; Yin: beta's input; bias: a named weight, or none
void lin(const float* X, const std::string& w, float* Y, size_t rows, int in, int out, float beta = 0.f,
         const float* bias = nullptr, float alpha = 1.f, const float* Yin = nullptr);
void lin(const half* X, const std::string& w, float* Y, size_t rows, int in, int out, float beta = 0.f,
         const float* bias = nullptr, float alpha = 1.f, const float* Yin = nullptr);
void linH(const half* X, const std::string& w, half* Y, size_t rows, int in, int out, const float* bias = nullptr,
          bool gelu = false);
void prepareWeights();
extern bool HALF_GEMM;            // every float32 GEMM's operands rounded to half (the cuda port's TF32 / FAST_16F)
RelIdx relIdx();
// a weight interleaved for gemmSwiglu: [rows][2I] = [a | b] -> blocks of 8 (a_0..a_7 b_0..b_7 a_8..)
const half* swigluPairs(const std::string& key, const half* w, int rows, int I);
// ...interleaved in the tensor's own memory, for a weight read by nothing else
const half* swigluPairsInPlace(const std::string& name, int rows, int I);
// two weights [rows][I] each -> the same interleaving, a from the first and b from the second
const half* swigluPairs2(const std::string& key, const half* a, const half* b, int rows, int I);

// ---------------------------------------------------------------- the language model (tower.mm)
struct Esmc { int rows, model, heads, ffn, layers, pair; float residualScale = 1.f; };
// the tower and the shim: ids [rows] -> per-token states "shim.tokens" [T, pair], and the pair term lmZ [T, T, pair]
void languageModel(const Esmc& e, const int* ids, const int* seq, const int* tokenToRow, int T, float* lmZ);

// ---------------------------------------------------------------- the trunk (trunk.mm)
void zInit(int T, int C, const float* sInputs, int Si, const float* lmZ, float* z);
// nextFollows: block b + 1 runs next on this pair, nothing between (its first norm is emitted by this block)
void trunkBlock(float* pair, const float* mask, int L, int C, const std::string& prefix, int b, bool nextFollows = false,
                const std::string& lastNext = "");
void trunkBlock(half* pair, const float* mask, int L, int C, const std::string& prefix, int b, bool nextFollows = false,
                const std::string& lastNext = "");
void emitTrunkLn(const void* x, const std::string& norm, half* buf);
void prepareTrunkWeights();
void prepareAtomWeights();
void prepareDiffusionWeights();
bool halfPairBlocks(int C);     // the blocks over a half pair here
// (z is given back and made again while the blocks run on a half copy: a new pointer)
// the full ESMFold2's MSA encoder over z_init, in place (trunk.mm)
// --msa-draw=slot|native: how a drawn row's all-gap chain segments are treated (trunk.mm msaEncode; the default slot)
extern std::string EF2_MSA_DRAW;
bool msaDrawFlag(const char* f);
// pass: the trunk pass this encoding is for - biohub runs the MSA encoder inside every pass on a fresh row draw (esm
// 3.4.1 and 3.5.0 _run_one_loop), the column mask the fold's; cuda/ef2's msa.cuh. EF2_PASS_MSA: main.mm sets it past
// msaMaxDepth rows, and the trunk calls it at the top of every pass after the first
inline uint64_t msaPassSeed(uint64_t seed, int pass) { return seed ^ 0x4d5341ull ^ ((uint64_t)pass * 0x9e3779b97f4a7c15ull); }
// depthLimit, maskRate: --msa-max-depth and --msa-column-mask-rate (0 and -1: the checkpoint's msaMaxDepth and
// msaColumnMaskRate), as cuda/ef2's msaDraw takes them
void msaEncode(float* zi, const float* sInputs, int T, int C, int Si, uint64_t seed, int pass = 0, int depthLimit = 0,
               float maskRate = -1);
extern std::function<void(float*, int)> EF2_PASS_MSA;
// the language model's dropout: biohub's ESMFold2Processor.fold sets 0.3 on every model - on a released one a fresh
// mask each pass, over the checkpoints' 0.25 (meta/lmDropout); on the experimental tier one mask a fold over z_init's
// language-model term (main.mm); cuda/ef2's trunk.cuh
constexpr float EF2_FOLD_LM_DROPOUT = 0.3f;
// lmZ, seed: the released models' recycle (parcae: f/recycle/decay) reads the language model's pair every pass
// lmDropout: --lm-dropout, the language model's pair dropped each pass (EF2_FOLD_LM_DROPOUT unless set)
void foldingTrunk(int T, int C, const float* zInit, float*& z, int loops, const float* lmZ = nullptr, uint64_t seed = 0,
                  float lmDropout = EF2_FOLD_LM_DROPOUT);
// the page's contact map: the softmax mass under each pair's threshold - [T * T] on the host
std::vector<float> contactMap(const float* z, int T, int C);
// --save-distogram: the distogram head's probabilities [T, T, bins] (the softmax over the bins) as probsPath, and/or
// --distogram-logits: the logits themselves as logitsPath - one projection, each block written to either (cuda/ef2's)
void saveDistogram(const float* z, int T, int C, const std::string& logitsPath, const std::string& probsPath);

// ---------------------------------------------------------------- the atoms (atoms.mm)
struct AtomCtx { int A, C, heads, hidden; const float* mask; const float* cosT; const float* sinT;
                 const int* valid; int nValid; const int* tokenStart; const int* tokenAtoms; half* ctxh; };
struct Atoms { AtomCtx ctx; float* c0; };
extern int INPUTS_HALF_WINDOW;
Atoms prepareAtoms(int A, const std::string& prefix, float* copyOut = nullptr, half* siluH = nullptr, float* siluF = nullptr);
void freeAtoms(Atoms& at);
void swaStack(const AtomCtx& a, float* x, const float* cond, const std::string& prefix, int blocks, int halfWindow,
              const float* preMod = nullptr, bool preXm = false);
void inputsEmbedder(int T, int A, float* sInputs, int sWidth);

// ---------------------------------------------------------------- the diffusion module and its sampler (diffusion.mm)
// geometric, exponential, churn: the discretisation options af3's SamplerOptions has (after Blitz) - the levels
// evenly spaced in log sigma (the zero and max_sigma's cap kept), the step x = r^S x_noisy + (1 - r^S) d with
// r = sigma' / t in place of Euler's, and the noise injection off. The defaults are biohub's own sampler (cuda/ef2's):
// 200 scheduled steps (134 run under the 256 cap) is what biohub's fold() runs - esm 3.5.0's ESMFold2Processor.fold -
// where the checkpoint's inference_num_steps (14, 10 run) is only model.forward's default
struct SamplerSettings { int steps = 200; double sMax = 160, sMin = 4e-4, p = 8, maxSigma = 256, gamma0 = 0.605,
                         gammaMin = 1.107, noiseScale = 0.901, stepScale = 1.638;
                         bool geometric = false, exponential = false, churn = true; };
// a discretisation flag read into s (--schedule=karras|geometric, --update=euler|exponential, --no-churn); false for
// any other flag, and an unknown value refused by name
bool samplerFlag(const char* f, SamplerSettings& s, bool* bad = nullptr);   // (bad: said and recorded, not exit - a serve job)
struct Denoiser {
  int T, A, Cz, Ct, heads, tokenBlocks, Si, atomBlocks;
  float sigma;
  Atoms atoms;
  std::vector<half*> biases;       // a token block's pair bias, [H][T][stride] in log2 units
  half* biasBuf = nullptr;
  int stride;
  const float* sInputs;
  float* sBase = nullptr; float* single; float* snScaled; float* G; float* scales; float* level;
  float* encMod = nullptr; float* decMod = nullptr;
  int entries;
};
Denoiser makeDenoiser(int T, int A, const float* zTrunk, const float* sInputs);
void freeDenoiser(Denoiser& d);
void denoise(const Denoiser& d, const float* xNoisy, float t, float* xDenoised);
// the whole sampler: the final coordinates [A, 3]; onStep(denoised positions on the device, step, steps)
std::vector<float> sample(const Denoiser& d, const SamplerSettings& s, uint64_t seed, int* stepsRun,
                          const std::function<void(const float*, int, int)>& onStep = nullptr);
// K samples of one trunk walked together, each the bytes sample() gives its seed (diffusion.mm)
std::vector<std::vector<float>> sampleMany(const Denoiser& d, const SamplerSettings& s, const std::vector<uint64_t>& seeds,
                                           int* stepsRun, const std::function<void(const float*, int, int)>& onStep = nullptr);

// ---------------------------------------------------------------- the confidence head (confidence.mm)
// chainPair [nc][nc] / chainPtm / chainIptm: AlphaFold 3's chain-level scores (cpp/featurise/ptm.h, every port's), the
// chains by asym id; ptm and iptm ESMFold2's own (every token an anchor, d0 from every token)
// pairChainsIptm [nc][nc]: ESMFold2's own pair_chains_iptm[c][a] - the best anchor in chain a over chain c, on the global
// d0 even on the diagonal - only with `scores` (--confidence-arrays), cuda/ef2's
struct Confidence { std::vector<float> plddtAtom, plddtToken, pae, pairChainsIptm; std::vector<double> chainPair, chainPtm, chainIptm;
                    double ptm, iptm, meanPlddt; };
// (the trunk's pair is read once, then given back: zTrunk is null after)
Confidence confidenceHead(int T, int A, float*& zTrunk, const float* sInputs, int Si, const float* xDevice, bool scores = false);

// ---------------------------------------------------------------- output (output.mm)
void writePdb(const std::string& templatePath, const std::string& out, const std::vector<float>& x,
              const std::vector<float>* bfactor = nullptr);
void writeStructure(const std::string& dir, const std::string& out, const std::vector<float>& x,
                    const std::vector<float>& bfactor, int tokens);
void writeConfidences(const std::string& pdb, int T, const Confidence& conf, const std::vector<float>& contacts);
// a fold's files are named <stem>_*: --out less its .pdb or .cif (a CIF fold wrote export.cif_confidences.json; cuda/ef2's)
inline std::string outStem(const std::string& out) {
  const bool ext = out.size() > 4 && (!out.compare(out.size() - 4, 4, ".pdb") || !out.compare(out.size() - 4, 4, ".cif"));
  return ext ? out.substr(0, out.size() - 4) : out;
}
