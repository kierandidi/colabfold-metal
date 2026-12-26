// RFD4-Proteina natively on Metal: the design model `webgpu/rfd4p/` runs in the page and `cuda/rfd4p/` runs on
// NVIDIA, written for Apple's GPUs against core/. One port's worth of names and layouts, read from NVIDIA's checkpoint
// as af3-any-model publishes it (rfd4p/rfd4p.int8.bin.zst and its config.json): every tensor under its PyTorch name.
//
// 🔴 THE REFERENCE IS THE BUNDLE'S OWN ARITHMETIC, NOT THE VENDOR CHECKPOINT. `--oracle=` reads what
// `cuda/rfd4p/export_input.mjs --oracle=` wrote from `cpu/rfd4p/reference.js` over these same weights
// (tools/rfd4p-bundle-to-safetensors.mjs dequantises the shards for it), so the quantisation is on both sides of
// every comparison and cancels: a residual is this port's, not the weights'. It is the argument bioemu2/ makes
// for holding itself to the page's int5 bundle, and it is what makes a Mac with no 1.7 GB checkpoint able to gate.
// 🔴 AND AN ORACLE WRITTEN OVER THE PAGE'S OLD int8 BUNDLE IS NOT OVER THESE WEIGHTS: af3-any-model's int8 is a different
// coding of the same checkpoint (relative RMS 5.4e-3 against float32, the bundle's 4.6e-3). Write the oracle over
// rfd4p.bin.zst (float32) and run --oracle with that directory as --weights=, or the residual is the two codings.
#pragma once
#include "core.h"
#include "kernels.h"
#include "model.h"
#include "policy.h"
#include <string>

using namespace mt;

// The trunk's widths. Read off the weights rather than from config.json, and checked: a checkpoint whose shapes disagree
// with what these kernels are built for is refused by name (`checkDims`).
struct Dims {
  int n = 0;            // tokens (the input's meta/n)
  int nRecycle = 1;
  int D = 768;          // token_dim
  int P = 384;          // pair_repr_dim
  int C = 256;          // dim_cond
  int H = 12;           // nheads
  int T = 256;          // tri_mult_c
  int layers = 14;
  int latent = 32;      // local_latents_linear out
  int types = 147;      // sequence_readout out
  bool hasSeqReadout = true;
  bool hasInsertion = true;
  bool hasTriMult = false;
  bool hasRecycle = true;
  bool hasZRecycle = true;
  bool hasPairCond = true;
  bool useQkln = true;
  int transExp = 4;     // token transition SwiGLU expansion (legacy summary)
  int condExp = 2;      // cond transition SwiGLU expansion (legacy summary)
  int transInner = 0;   // token transition SwiGLU inner dim (derived from weights)
  int condInner = 0;    // cond transition SwiGLU inner dim (derived from weights)
  int condInner1 = 0;   // transition_c_1 SwiGLU inner dim (validated at load)
  int condInner2 = 0;   // transition_c_2 SwiGLU inner dim (validated at load)
  bool ln = false;      // false: RMSNorm, true: LayerNorm
  uint32_t triGate = 0; // 0: sigmoid, 1: silu
  uint32_t pairWriteMode = 1; // 0: hadamard, 1: outer sum (stock default)
  int cfgHeads = 0;     // optional trunk nheads from config.json
  int cfgBbParam = 0;   // optional bb_ca output_parameterization (0: v, 1: x_1)
  int cfgLlParam = 0;   // optional local_latents output_parameterization (0: v, 1: x_1)
  bool cfgHasFeatsSeq = false;
  std::vector<std::string> cfgFeatsSeq;
  bool cfgHasFeatsPair = false;
  std::vector<std::string> cfgFeatsPair;
  int cfgSeqSepDim = 64;
  bool cfgHasDistDim = false;
  int cfgDistDim = 30;
  double cfgDistMin = 0.1;
  double cfgDistMax = 3.0;
  rfd4p_policy::ConfigOffsets cfgOffsets;
  std::vector<uint8_t> hasPairUpdate;
  std::vector<uint8_t> hasTriMultLayer;
  std::vector<int> triMultCLayer;
  std::vector<int> pairTransHiddenLayer;
  std::vector<int> transInnerLayer;
  std::vector<uint8_t> layerHasQkln;
  std::vector<uint8_t> layerHasPairBias;
  std::vector<uint8_t> layerHasPairBiasB;
  int seqDim = 0;       // the sequence features' width (897 at this checkpoint)
  int condDim = 0;      // 609
  int pairDim = 0;      // 107
  int pairCondDim = 0;  // 512
};
extern Dims D_;

// Exact integer metadata readers shared across main.mm and sampler.mm: validate both the parsed
// double and (when Model::metaRawToken is available) the raw model.idx decimal token so values
// like 1.00000000000000001 fail while remaining standalone-buildable against main's mt::Model.
template <class ModelT>
inline auto tryMetaRawToken(const ModelT& model, const std::string& key, int)
    -> decltype(model.metaRawToken(key)) {
  return model.metaRawToken(key);
}
template <class ModelT>
inline const std::string* tryMetaRawToken(const ModelT&, const std::string&, long) {
  return nullptr;
}

inline int exactIntMetaRequired(const std::string& key) {
  const double raw = M.meta(key);
  int parsed = 0;
  if (!rfd4p_policy::parseExactIntMeta(raw, parsed))
    die("rfd4p: metadata %s must be a finite exact integer, got %g", key.c_str(), raw);
  if (const std::string* rawTok = tryMetaRawToken(M, key, 0)) {
    int parsedRaw = 0;
    if (!rfd4p_policy::parseExactIntMetaString(*rawTok, parsedRaw) || parsedRaw != parsed)
      die("rfd4p: metadata %s must be an exact integer token, got '%s'", key.c_str(), rawTok->c_str());
  }
  return parsed;
}

inline int exactIntMeta(const std::string& key, int fallback) {
  if (!M.has(key)) return fallback;
  return exactIntMetaRequired(key);
}

// ---------------------------------------------------------------- weights.mm
// the checkpoint under "w/", every tensor float32 (float16 where `--f16` asks and a GEMM can take it)
void loadWeights(const std::string& dir, const std::string& configPath = {});
void checkDims();
extern bool HALF;
// `--no-insertion`: the unindexed motif is NOT grafted onto the token the head names, as
// cuda/rfd4p's own flag has it - the design is written without the motif's annotations, which is
// also what happens when the mapping cannot be applied.
extern bool NO_INSERTION;

// ---------------------------------------------------------------- ops.mm
// Y[rows, out] = X[rows, in] W[out, in]^T (+ bias) - torch's layout, which every tensor in this checkpoint uses
void lin(const float* X, const std::string& w, float* Y, size_t rows, int in, int out, const float* bias = nullptr,
         bool relu = false);
// the same with HALF operands and a half result: the pair track's path under `--f16`, where staging an f32
// operand would mean a conversion pass of its own (measured at 18.6% of a step before these existed)
void linH(const half* X, const std::string& w, half* Y, size_t rows, int in, int out, const float* bias = nullptr,
          bool relu = false,
          int ldy = 0);
void linHF(const half* X, const std::string& w, float* Y, size_t rows, int in, int out, const float* bias = nullptr,
           bool relu = false);
// two or more biases concatenated, built once (the companion to `weightStack`)
const float* biasStack(const std::string& key, const std::vector<std::string>& names);
// a projection's weight with the RMSNorm before it folded in, so the normed activations never exist
const half* weightTimesNorm(const std::string& key, const std::string& weight, const std::string& norm,
                            int out, int in);
// the four triangle projections packed for core's fused gate (blocks of 8, quartered), built once
const half* triGateWeight(const std::string& prefix, int T, int P);
// that gate's per-pair-row mask, all ones: this triangle masks nothing
const float* triGateOnes(size_t rows);
// a half weight [out][in] transposed to [in][out], built once and kept: what core's fused gated add takes
const half* weightT(const std::string& name);
// several half weights of one shape stacked into [k * out][in], built once and kept: four projections that
// share an input become one GEMM four times the size and a quarter of the dispatches
const half* weightStack(const std::string& key, const std::vector<std::string>& names);
// a tensor that may not be in this checkpoint (`tri_mult_bias: false` leaves the triangle's biases out, and the
// CPU reference reads every one of them optionally): its float32 bytes, or null
const float* opt(const std::string& name);
// y = Norm(x) * w (+ b), RMSNorm when !ln, LayerNorm when ln
void rmsNorm(const float* x, float* y, size_t rows, int C, const float* w, float eps = 1e-5f);
void normRows(const float* x, float* y, size_t rows, int C, const float* w, const float* b, bool ln, float eps = 1e-5f);
void normRowsH(const float* x, half* yh, size_t rows, int C, const float* w, const float* b, bool ln, float eps = 1e-5f);
// g[r][i] = silu(h[r][I + i]) * h[r][i], from the one [rows][2I] product `swish_linear.0` makes
void swiglu(const float* h, float* g, size_t rows, int I);
// one SwiGLU transition (`transition_c_1`, `transition_c_2`): inner validated and cached at load time, no bias
int checkedSwigluInner(const std::string& prefix, int expectedDim);
void transition(const float* x, float* y, size_t rows, int dim, int inner, const std::string& prefix, float* hid, float* gated);
// AdaptiveLayerNorm against a conditioning row per row: y = RMS(x) * sigmoid(gamma) + beta, where gamma and beta
// are that layer's projections of RMSNorm(cond, norm_cond.weight) - `prefix` is the adaLN's (e.g. "....mhba.adaln")
void adalnRows(const float* x, const float* cond, const std::string& prefix, float* y, size_t rows, int dim,
               int condDim = 0, bool ln = false, half* yh = nullptr);
// 🔴 EVERY LAYER'S adaLN CONDITIONING IN ONE GEMM, because none of it depends on the activations: gamma and beta
// are projections of `c` alone, so a trunk pass can compute all twenty-eight pairs at once instead of six
// dispatches a layer. `rms0 = c / rms(c)` is weight-free, and each adaLN's own `norm_cond` scale folds into its
// projection - so one [n][C] norm and one [n][layers * 4 * D] product replace 168 dispatches at depth two.
// Returns the buffer; a layer reads its window at `(layer * 4 + which * 2) * D` with a row stride of
// `layers * 4 * D`. `which` is 0 for the attention's adaLN and 1 for the transition's.
const float* precomputeCond(const float* c, size_t rows, int layers, int dim, int condDim,
                            const std::string& layerPrefix = "nn.transformer_layers.", bool ln = false);
int condStride(int layers, int dim);
void adalnPre(const float* x, const float* gb, int layer, int which, int layers, float* y, size_t rows, int dim,
              half* yh = nullptr, bool ln = false);
// one SwiGLU transition with half operands throughout (`--f16`): the product, the gate and the projection
void transitionH(const half* x, half* y, size_t rows, int dim, int inner, const std::string& prefix, half* hid,
                 half* gated);
// x += y * sigmoid(scale_output's gamma of `cond`) - AdaptiveOutputScale and the block's residual
void scaleAdd(float* x, const float* y, const float* cond, const std::string& prefix, size_t rows, int dim,
              int condDim = 0);
// rows picked out by index, and put back: `out[r] = in[idx[r]]` and `out[idx[r]] = in[r]`
void gatherRows(const float* in, float* out, const int* idx, size_t rows, int C);
void scatterRows(const float* in, float* out, const int* idx, size_t rows, int C);
// the largest n this port's float32 attention takes (its scores live in threadgroup memory)
constexpr int LF_ATTN_MAX_N = 6144;

// ---------------------------------------------------------------- decoder.mm
// The autoencoder's decoder: latents and alpha carbons in, all-atom coordinates out. Its widths are read from
// the checkpoint's tensors rather than hardcoded; pair-track autoencoder checkpoints are refused during loadWeights.
struct Z {
  float* f = nullptr;
  half* h = nullptr;
  bool half_() const { return h != nullptr; }
  bool any() const { return f != nullptr || h != nullptr; }
};
struct AeDims {
  int layers = 12, D = 768, C = 128, H = 12, feat = 0, types = 147, latent = 32, transExp = 4, transInner = 0;
  bool ln = true;
  int cfgHeads = 0;     // optional nheads from config.json
  bool cfgNormSet = false;
  bool cfgLn = true;
  std::vector<int> transInnerLayer;
  std::vector<uint8_t> layerHasQkln;
};
struct DecDims : AeDims {
  bool absCoors = true; // stock DecoderTransformer default: absolute coordinates in nm
  DecDims() { feat = 214; }
};
extern DecDims DD_;
void checkDecoderDims();
// the decoder's input features [n][DD_.feat] (ca_coors_nm, z_latent_seq, the token-type embedding, the C_SEQ
// embedding), built on the host as every other port builds them
void decoderFeatures(const float* caNm, const float* zLatent, const int* tokenType, const int* seq, const float* pad,
                     float* feats);
// the three heads over the ATTENDED rows: logits [na][DD_.types], the structure's 37 relative offsets [na][111], and
// each slot's presence [na][37]. `s` is the finished stack; `na` rows of it.
// `sInitOut` and `perLayer` ([layers][na][D]) are the gate's taps and may be null; DEC_TAP_ADA and DEC_TAP_ATTN
// take layer 0's adaLN and attention outputs the same way (the oracle records both).
void decode(const float* feats, const int* attnIdx, int na, float* sOut, float* logits, float* coors, float* presence,
            float* sInitOut = nullptr, float* perLayer = nullptr);
extern float* DEC_TAP_ADA;
extern float* DEC_TAP_ATTN;
// one decoder layer in place on `rows` gathered rows - the gate's per-stage arm drives it directly
void decoderLayerOne(int layer, float* s, const float* c, size_t rows);
// one layer of either half of the autoencoder ("autoencoder.decoder." / "autoencoder.encoder.")
void aeLayer(const std::string& prefix, const AeDims& ad, int layer, float* s, const float* c, size_t rows);

// ---------------------------------------------------------------- encoder.mm
// The autoencoder's encoder: all-atom coordinates in, a token's local latents out - what a partial-diffusion
// or inverse-folding run starts from. `cpu/rfd4p/encoder.js` is the spec; the layers are the decoder's.
struct EncDims : AeDims { EncDims() { feat = 1587; } };
extern EncDims ED_;
void checkEncoderDims();
// the encoder's [n][ED_.feat] features, built on the host from the structure (its offsets read off the input's
// metadata, which the featuriser derives from `feats_seq` rather than anybody typing them in)
void encoderFeatures(int n, const float* coorsNm, const float* atomMask, const float* chainIid,
                     const float* bondCounts, const int* element, const int* charge, float* feats);
// the latents: `mean` and `logScale` over the attended rows ([na][ED_.latent] each). The sampled z is the mean plus
// eps * exp(logScale); the gate's arm is the deterministic one (z = mean), as the reference's is.
void encode(const float* feats, const int* attnIdx, int na, float* mean, float* logScale);

// ---------------------------------------------------------------- trunk.mm
// c = transition_c_2(transition_c_1(cond_factory(features))) over `rows` conditioning rows
void condC(const float* condFeats, float* c, size_t rows);
// s_init = init_repr_factory(seq features)
void initSingle(const float* seqFeats, float* sInit);
// z_init = AdaLN(RMSNorm(pair_repr_builder(pair features)), RMSNorm(pair cond)) - the pair conditioning is one row
void initPair(const float* pairFeats, const float* pairCondFeats, Z zInit);
// one `MultiheadAttnAndTransition` block, in place on `s`: the pair-biased gated attention under its adaLN and
// output scale, then the SwiGLU transition under its own, each with a residual
// `cH`: the conditioning in half, where the caller has it - then the two output scales go through core's
// fused gated add (`x += y sigmoid(c Wg)`) instead of a GEMM and a pass of their own
void tokenLayer(int layer, float* s, Z z, const float* c, const half* cH = nullptr,
                const float* gb = nullptr);
// one `PairReprUpdate`, in place on `z`: the pair write from the single track, the outgoing and incoming
// triangle multiplications, and the pair transition - each with a residual
void pairUpdate(int layer, const float* s, Z z);
void pairUpdateAt(const std::string& prefix, int layer, const float* s, Z z, int n, int D, int P, int T,
                  uint32_t pairWriteMode = 1, uint32_t triGate = 0, bool hasTriMult = true, int transHidden = 0);
// the finished trunk's outputs: the alpha carbons (3), the local latents (32), the sequence logits (147), and the
// insertion logits (n x n, or null for none)
void heads(const float* s, float* bbCa, float* localLatents, float* logits, float* insertion);
// one cycle's input: s = s_init + Lin(RMSNorm(s)), z = z_init + Lin(RMSNorm(z))
void recycleIn(const float* sInit, Z zInit, float* s, Z z);
// the whole trunk over one step's features; `s` and `z` must start at zero, `insertion` may be null
void trunkForward(const float* seqF, const float* cond0, const float* cond1, const float* pairF,
                  const float* pairCondF, int nRecycle, float* s, Z z, float* bbCa, float* latents,
                  float* logits, float* insertion);

// ---------------------------------------------------------------- sampler.mm
// The flow sampler: `shared/rfd4p/flow.js`'s schedules and `simulation_step`, over a generation exported by
// `cuda/rfd4p/export_input.mjs --generate` (the features once, the noise replayed, the per-step conditioning
// precomputed). What moves per step is 35 of the 897 sequence columns and the pair track's 30 distance bins.
struct Modality {
  std::vector<double> ts, gt;      // nsteps + 1 times, nsteps noise levels
  int mode = 0;                    // 0 vf_tsr, 1 vf, 2 sc
  int outputParam = 0;             // 0 v (velocity), 1 x_1 (clean target)
  double tsrK = 1, tsrSigma = 1, scn = 1, odeLim = 1, odeBelow = 0;
  bool center = false;
};
// one modality's schedule, built from the exported sampling metadata (`samplingMeta`'s fields)
Modality modalitySchedule(const char* tag, int nsteps);
bool stochasticStep(double t, const Modality& m);
// a whole generation from an exported `-gen` directory. When `GATE_CHECK` is set, every step's noised state and
// clean estimate are held to the dump's own trajectory as they are produced.
// `metricsPath` empty asks for no metrics; `dumpSample` empty, for no sample dump.
int generate(const std::string& genDir, const std::string& outPath, int designs = 1, uint64_t seed = 0,
             const std::string& metricsPath = "", const std::string& dumpSample = "",
             const std::string& refold = "");
// the gate's comparison, set by main where there is an oracle to compare against: ours (on the device) against
// the dump's tensor `key`, at `bound`, returning the relative RMS. Null when nothing is being held.
extern double (*GATE_CHECK)(const char* label, const std::string& key, const float* ours, size_t n, double bound);
extern double GATE_TRAJ_BOUND;
// the noised state's own bound: a step's `score` divides by (1 - t), so at the last step the velocity's error
// arrives amplified where the clean estimate x1 - which does not divide by anything - does not
extern double GATE_TRAJ_XT_BOUND;

// ---------------------------------------------------------------- chirality.mm
// `align_chirality`, recomputed every step: the clean packed vectors rotated onto the directions their frame's
// neighbours have in the current noisy state. `out` is [n][18] and starts as a copy of `chirClean`.
void alignChirality(int n, const float* caNm, const float* chirClean, const int* frames, size_t framesLen,
                    const int* owners, size_t ownersLen, const float* pad, int frameWidth, float* out);

// ---------------------------------------------------------------- output.mm
// the decoder's C_SEQ: the job's conditioned residues kept, an emitted token with none taking the argmax of the
// trunk's logits over its TOKEN TYPE's allowed residues. Returns how many it filled.
int sequenceForDecoder(int n, const float* logits, const int* condSeq, const int* tokenType, const float* emit,
                       int* seq);
// 🔴 THE RECORDS, THE WRITERS AND THE DESIGN METRICS LIVE IN design.h, which pulls in the host half of
// cuda/rfd4p's own `generate.cuh` and `metrics.h` as rfd4p/derive.sh extracts them at build time. Only the
// three files that need them include it, since it carries the whole of both.
