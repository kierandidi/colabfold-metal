// The autoencoder's encoder: a structure's atoms in, each token's 32 local latents out.
//
// `cpu/rfd4p/encoder.js` is the spec. The transformer is the decoder's - `aeLayer` under this prefix - so what is
// here is the 1587-wide feature assembly and the head:
//   s_init = init_repr_factory(token type, the 37 atoms absolute and CA-relative with their masks, the chain
//            index, the incident bond-type counts, and each atom's element and charge embedded)
//   12 x   the same LayerNorm layers, over the ATTENDED rows
//   head   LayerNorm then latent_decoder_mean_n_log_scale -> [na][64], split into the mean and the log scale
//
// 🔴 THE GATE'S ARM IS THE DETERMINISTIC ONE AND THAT IS NOT A SIMPLIFICATION. The sampled latent is
// `mean + eps * exp(logScale)` with eps drawn from the SAMPLER's stream, so comparing a sampled z would compare
// two Box-Muller implementations rather than two encoders; the reference's own export takes `deterministic: true`
// for exactly that reason, and the draw is covered where it belongs - in the generation loop's replayed noise.
#include "rfd4p.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

EncDims ED_;

namespace {
struct EncFeatLayout {
  int fdim = 0, ttDim = 0, chDim = 0;
  int oAbs = 0, oRel = 0, oChain = 0, oBonds = 0, oElCh = 0;
  int ttRows = 0, elRows = 0, elDim = 0, chRows = 0, slot = 0;
  std::string ttName, elName, chName;
};

EncFeatLayout resolveEncoderLayout(int fdim) {
  EncFeatLayout L{};
  L.fdim = fdim;
  L.ttDim = (int)M.meta("meta/encTtDim", 32);
  L.chDim = (int)M.meta("meta/encChargeDim", 16);
  L.oAbs = (int)M.meta("meta/encOffAbs", 32);
  L.oRel = (int)M.meta("meta/encOffRel", 180);
  L.oChain = (int)M.meta("meta/encOffChain", 328);
  L.oBonds = (int)M.meta("meta/encOffBonds", 329);
  L.oElCh = (int)M.meta("meta/encOffElCh", 699);
  const int ttCreator = (int)M.meta("meta/encTtCreator", 0);
  const int elChCreator = (int)M.meta("meta/encElChCreator", 5);
  const std::string P = "autoencoder.encoder.init_repr_factory.feat_creators.";
  L.ttName = "w/" + P + std::to_string(ttCreator) + ".embedding.weight";
  L.elName = "w/" + P + std::to_string(elChCreator) + ".element_embedding.weight";
  L.chName = "w/" + P + std::to_string(elChCreator) + ".charge_embedding.weight";
  L.ttRows = (int)M.dim(L.ttName, 0);
  const int ttEmbDim = (int)M.dim(L.ttName, 1);
  L.elRows = (int)M.dim(L.elName, 0);
  L.elDim = (int)M.dim(L.elName, 1);
  L.chRows = (int)M.dim(L.chName, 0);
  const int chEmbDim = (int)M.dim(L.chName, 1);
  if (L.ttRows <= 0 || ttEmbDim <= 0 || L.elRows <= 0 || L.elDim <= 0 || L.chRows <= 0 || chEmbDim <= 0)
    die("rfd4p encoder: invalid embedding dimensions");
  if (L.ttDim <= 0 || L.ttDim > fdim || L.ttDim != ttEmbDim)
    die("rfd4p encoder: encTtDim (%d) invalid for feature width (%d) and token_type embedding width (%d)",
        L.ttDim, fdim, ttEmbDim);
  if (L.chDim <= 0 || L.chDim != chEmbDim)
    die("rfd4p encoder: encChargeDim (%d) does not match charge embedding width (%d)", L.chDim, chEmbDim);
  if (L.elDim > fdim || L.chDim > fdim || L.elDim + L.chDim > fdim / 37)
    die("rfd4p encoder: element+charge slot width (%d+%d) exceeds feature width %d", L.elDim, L.chDim, fdim);
  L.slot = L.elDim + L.chDim;
  if (L.oAbs < 0 || L.oAbs + 148 > fdim || L.oRel < 0 || L.oRel + 148 > fdim || L.oChain < 0 || L.oChain >= fdim ||
      L.oBonds < 0 || L.oBonds + 370 > fdim || L.oElCh < 0 || L.oElCh + 37 * L.slot > fdim)
    die("rfd4p encoder: feature block offsets out of bounds for width %d", fdim);
  return L;
}
}  // namespace

void checkEncoderDims() {
  auto dim = [](const std::string& name, int k) { return (int)M.dim("w/autoencoder.encoder." + name, k); };
  int layers = 0;
  while (M.has("w/autoencoder.encoder.transformer_layers." + std::to_string(layers) + ".mhba.mha.to_qkv.weight"))
    layers += 1;
  ED_.D = dim("init_repr_factory.linear_out.weight", 0);
  ED_.feat = dim("init_repr_factory.linear_out.weight", 1);
  ED_.latent = dim("latent_decoder_mean_n_log_scale.1.weight", 0) / 2;
  ED_.C = dim("transformer_layers.0.mhba.adaln.to_gamma.0.weight", 1);
  const int metaH = M.has("meta/encHeads") ? (int)M.meta("meta/encHeads", 0) : 0;
  if (ED_.cfgHeads > 0)
    ED_.H = ED_.cfgHeads;
  else if (metaH > 0)
    ED_.H = metaH;
  else
    die("rfd4p encoder: head count could not be determined from config.json or meta/encHeads");
  if (ED_.cfgHeads > 0 && ED_.H != ED_.cfgHeads)
    die("rfd4p encoder: head count mismatch (resolved=%d, config.json=%d)", ED_.H, ED_.cfgHeads);
  if (metaH > 0 && ED_.H != metaH)
    die("rfd4p encoder: head count mismatch (resolved=%d, meta/encHeads=%d)", ED_.H, metaH);
  ED_.layers = layers;
  if (ED_.D <= 0 || ED_.H <= 0 || ED_.D % ED_.H != 0 || ED_.C <= 0 || ED_.feat <= 0 || ED_.latent <= 0 ||
      ED_.layers <= 0)
    die("rfd4p encoder: invalid tensor dimensions D=%d C=%d H=%d feat=%d latent=%d layers=%d",
        ED_.D, ED_.C, ED_.H, ED_.feat, ED_.latent, ED_.layers);
  ED_.transInnerLayer.assign((size_t)layers, 0);
  ED_.layerHasQkln.assign((size_t)layers, 0);
  for (int l = 0; l < layers; ++l) {
    const std::string L = "autoencoder.encoder.transformer_layers." + std::to_string(l) + ".";
    const std::string MHA = L + "mhba.mha.";
    const bool hasQ = M.has("w/" + MHA + "q_layer_norm.weight");
    const bool hasK = M.has("w/" + MHA + "k_layer_norm.weight");
    if (hasQ != hasK)
      die("rfd4p encoder: incomplete QK-norm weights at layer %d (q=%d, k=%d)", l, (int)hasQ, (int)hasK);
    ED_.layerHasQkln[(size_t)l] = (hasQ && hasK) ? 1 : 0;
    ED_.transInnerLayer[(size_t)l] = checkedSwigluInner(L + "transition.transition", ED_.D);
  }
  ED_.transInner = ED_.transInnerLayer[0];
  ED_.transExp = ED_.transInner / ED_.D;
  ED_.ln = ED_.cfgNormSet ? ED_.cfgLn
                          : M.has("w/autoencoder.encoder.transformer_layers.0.mhba.mha.node_norm.bias");
  (void)resolveEncoderLayout(ED_.feat);
}

void encoderFeatures(int n, const float* coorsNm, const float* atomMask, const float* chainIid,
                     const float* bondCounts, const int* element, const int* charge, float* feats) {
  if (n <= 0) die("rfd4p encoder: invalid token count %d", n);
  const EncFeatLayout L = resolveEncoderLayout(ED_.feat);
  const int fdim = L.fdim, ttDim = L.ttDim, chDim = L.chDim;
  const int oAbs = L.oAbs, oRel = L.oRel, oChain = L.oChain, oBonds = L.oBonds, oElCh = L.oElCh;
  const int ttRows = L.ttRows, elRows = L.elRows, elDim = L.elDim, chRows = L.chRows, slot = L.slot;
  const float* ttTab = M.hostF(L.ttName);
  const float* elTab = M.hostF(L.elName);
  const float* chTab = M.hostF(L.chName);
  if (!M.has("in/tokenType") || M.len("in/tokenType") != (size_t)n)
    die("rfd4p encoder: input tensor in/tokenType has %zu elements, expected %zu",
        M.has("in/tokenType") ? M.len("in/tokenType") : 0, (size_t)n);
  const int* tokenType = M.hostI("in/tokenType");

  std::vector<float> out((size_t)n * fdim, 0.f);
  for (int i = 0; i < n; ++i) {
    float* o = out.data() + (size_t)i * fdim;
    const int tt = tokenType[i];
    if (tt < 0 || tt >= ttRows)
      die("rfd4p encoder: token_type %d out of range [0, %d)", tt, ttRows);
    for (int k = 0; k < ttDim; ++k) o[k] = ttTab[(size_t)tt * ttDim + k];
    const bool caPlaced = atomMask[i * 37 + 1] != 0;
    const float ca[3] = {caPlaced ? coorsNm[(i * 37 + 1) * 3] : 0.f, caPlaced ? coorsNm[(i * 37 + 1) * 3 + 1] : 0.f,
                         caPlaced ? coorsNm[(i * 37 + 1) * 3 + 2] : 0.f};
    for (int a = 0; a < 37; ++a) {
      const size_t at = (size_t)i * 37 + a;
      const float m = atomMask[at] != 0 ? 1.f : 0.f;
      o[oAbs + 111 + a] = m;
      o[oRel + 111 + a] = m;
      if (m != 0.f) {
        for (int k = 0; k < 3; ++k) {
          const float v = coorsNm[at * 3 + k];
          o[oAbs + a * 3 + k] = v;
          o[oRel + a * 3 + k] = (float)(v - ca[k]);
        }
        const int el = element[at];
        if (el < 0 || el >= elRows)
          die("rfd4p encoder: element %d out of range [0, %d)", el, elRows);
        const int ch = std::min(chRows - 1, std::max(0, charge[at] + 4));
        for (int k = 0; k < elDim; ++k) o[oElCh + a * slot + k] = elTab[(size_t)el * elDim + k];
        for (int k = 0; k < chDim; ++k) o[oElCh + a * slot + elDim + k] = chTab[(size_t)ch * chDim + k];
      }
    }
    o[oChain] = chainIid[i];
    for (int k = 0; k < 370; ++k) o[oBonds + k] = bondCounts[(size_t)i * 370 + k];
  }
  upload(feats, out.data(), out.size() * 4);
}

void encode(const float* feats, const int* attnIdx, int na, float* mean, float* logScale) {
  const int D = ED_.D, C = ED_.C, fdim = ED_.feat, L = ED_.latent;
  const std::string P = "autoencoder.encoder.";
  float* fg = scratch<float>("enc.fg", (size_t)na * fdim);
  gatherRows(feats, fg, attnIdx, na, fdim);
  float* c = scratch<float>("enc.c", (size_t)na * C);
  fill(c, 0, (size_t)na * C * 4);

  float* s = scratch<float>("enc.s", (size_t)na * D);
  lin(fg, P + "init_repr_factory.linear_out.weight", s, na, fdim, D, opt(P + "init_repr_factory.linear_out.bias"));
  for (int l = 0; l < ED_.layers; ++l)
    aeLayer(P, ED_, l, s, c, na);

  float* hn = scratch<float>("enc.hn", (size_t)na * D);
  // Stock EncoderTransformer head always uses nn.LayerNorm regardless of block norm_type.
  layerNorm(s, hn, na, D, M.f("w/" + P + "latent_decoder_mean_n_log_scale.0.weight"),
            opt(P + "latent_decoder_mean_n_log_scale.0.bias"));
  float* flat = scratch<float>("enc.flat", (size_t)na * 2 * L);
  lin(hn, P + "latent_decoder_mean_n_log_scale.1.weight", flat, na, D, 2 * L,
      opt(P + "latent_decoder_mean_n_log_scale.1.bias"));
  copy2d(mean, L * 4, flat, 2 * L * 4, L * 4, na);
  copy2d(logScale, L * 4, flat + L, 2 * L * 4, L * 4, na);
}
