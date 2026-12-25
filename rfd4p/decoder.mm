// The autoencoder's decoder: a token's latents and its alpha carbon in, its 37 atoms out.
//
// `cpu/rfd4p/decoder.js` is the spec, and `webgpu/rfd4p/decoder.js` reads the same way:
//   c       is IDENTICALLY ZERO - the conditioning factory has no features, and two bias-free SwiGLU transitions
//           of zero are zero, so this port allocates it and never computes it
//   s_init  = init_repr_factory(the 214 features: ca_coors_nm, z_latent_seq, the token-type embedding, C_SEQ's)
//   12 x    [pair-biasless gated attention + SwiGLU transition], both under adaLNs - LayerNorm throughout, where
//           the trunk is RMSNorm throughout
//   heads   logit_linear (147), struct_linear (111 = 37 x 3 relative to the alpha carbon), atom_presence_linear (37)
//
// 🔴 THE ATTENDED ROWS ARE GATHERED AND THE ATTENTION RUNS UNMASKED OVER THEM, WHICH IS EXACT AND NOT AN
// APPROXIMATION. `attn = padding_mask & ~is_in_context_conditioning`, and the reference gives a masked key a score
// of -1e4 and zeroes a masked row at every stage; na rows with no mask at all compute the same numbers, as
// webgpu/rfd4p/decoder.js says in its own header. It also makes the decoder's cost the DESIGNED length rather than
// the input's, which for a binder on a big target is most of the work.
#include "rfd4p.h"
#include <cmath>
#include <cstring>
#include <vector>
#include "rfd4p/featurise/tables.inc"

DecDims DD_;
float* DEC_TAP_ADA = nullptr;
float* DEC_TAP_ATTN = nullptr;

void checkDecoderDims() {
  auto dim = [](const std::string& name, int k) { return (int)M.dim("w/autoencoder.decoder." + name, k); };
  int layers = 0;
  while (M.has("w/autoencoder.decoder.transformer_layers." + std::to_string(layers) + ".mhba.mha.to_qkv.weight"))
    layers += 1;
  DD_.D = dim("init_repr_factory.linear_out.weight", 0);
  DD_.feat = dim("init_repr_factory.linear_out.weight", 1);
  DD_.types = dim("logit_linear.1.weight", 0);
  DD_.C = dim("transformer_layers.0.mhba.adaln.to_gamma.0.weight", 1);
  const int metaH = M.has("meta/decHeads") ? (int)M.meta("meta/decHeads", 0) : 0;
  if (DD_.cfgHeads > 0)
    DD_.H = DD_.cfgHeads;
  else if (metaH > 0)
    DD_.H = metaH;
  else
    die("rfd4p decoder: head count could not be determined from config.json or meta/decHeads");
  if (DD_.cfgHeads > 0 && DD_.H != DD_.cfgHeads)
    die("rfd4p decoder: head count mismatch (resolved=%d, config.json=%d)", DD_.H, DD_.cfgHeads);
  if (metaH > 0 && DD_.H != metaH)
    die("rfd4p decoder: head count mismatch (resolved=%d, meta/decHeads=%d)", DD_.H, metaH);
  DD_.latent = D_.latent;
  if (M.has("w/autoencoder.decoder.init_repr_factory.feat_creators.2.embedding.weight") &&
      M.has("w/autoencoder.decoder.init_repr_factory.feat_creators.3.embedding.weight")) {
    const int ttDim = dim("init_repr_factory.feat_creators.2.embedding.weight", 1);
    const int seqDim = dim("init_repr_factory.feat_creators.3.embedding.weight", 1);
    const int rem = DD_.feat - 3 - ttDim - seqDim;
    if (rem > 0) DD_.latent = rem;
  }
  DD_.layers = layers;
  if (DD_.D <= 0 || DD_.H <= 0 || DD_.D % DD_.H != 0 || DD_.C <= 0 || DD_.feat <= 0 || DD_.types <= 0 ||
      DD_.latent <= 0 || DD_.layers <= 0)
    die("rfd4p decoder: invalid tensor dimensions D=%d C=%d H=%d feat=%d types=%d latent=%d layers=%d",
        DD_.D, DD_.C, DD_.H, DD_.feat, DD_.types, DD_.latent, DD_.layers);
  DD_.transInnerLayer.assign((size_t)layers, 0);
  DD_.layerHasQkln.assign((size_t)layers, 0);
  for (int l = 0; l < layers; ++l) {
    const std::string L = "autoencoder.decoder.transformer_layers." + std::to_string(l) + ".";
    const std::string MHA = L + "mhba.mha.";
    const bool hasQ = M.has("w/" + MHA + "q_layer_norm.weight");
    const bool hasK = M.has("w/" + MHA + "k_layer_norm.weight");
    if (hasQ != hasK)
      die("rfd4p decoder: incomplete QK-norm weights at layer %d (q=%d, k=%d)", l, (int)hasQ, (int)hasK);
    DD_.layerHasQkln[(size_t)l] = (hasQ && hasK) ? 1 : 0;
    DD_.transInnerLayer[(size_t)l] = checkedSwigluInner(L + "transition.transition", DD_.D);
  }
  DD_.transInner = DD_.transInnerLayer[0];
  DD_.transExp = DD_.transInner / DD_.D;
  DD_.ln = DD_.cfgNormSet ? DD_.cfgLn
                          : M.has("w/autoencoder.decoder.transformer_layers.0.mhba.mha.node_norm.bias");
}

void decoderFeatures(const float* caNm, const float* zLatent, const int* tokenType, const int* seq, const float* pad,
                     float* feats) {
  const int n = D_.n, fdim = DD_.feat, latent = DD_.latent;
  const std::string ttName = "w/autoencoder.decoder.init_repr_factory.feat_creators.2.embedding.weight";
  const std::string seqName = "w/autoencoder.decoder.init_repr_factory.feat_creators.3.embedding.weight";
  const float* ttTab = M.hostF(ttName);
  const float* seqTab = M.hostF(seqName);
  const int ttRows = (int)M.dim(ttName, 0), ttDim = (int)M.dim(ttName, 1);
  const int seqRows = (int)M.dim(seqName, 0), seqDim = (int)M.dim(seqName, 1);
  if (3 + latent + ttDim + seqDim > fdim)
    die("rfd4p decoder: feature layout %d exceeds width %d", 3 + latent + ttDim + seqDim, fdim);
  std::vector<float> buf((size_t)n * fdim, 0.f);
  float* out = buf.data();
  for (int i = 0; i < n; ++i) {
    if (pad && !pad[i]) continue;
    float* o = out + (size_t)i * fdim;
    for (int k = 0; k < 3; ++k) o[k] = caNm[i * 3 + k];
    for (int k = 0; k < latent; ++k) o[3 + k] = zLatent[(size_t)i * latent + k];
    const int tt = tokenType[i];
    if (tt < 0 || tt >= ttRows)
      die("rfd4p decoder: token_type %d out of range [0, %d)", tt, ttRows);
    for (int k = 0; k < ttDim; ++k) o[3 + latent + k] = ttTab[(size_t)tt * ttDim + k];
    if (seq[i] != 0) {
      const int sq = seq[i];
      if (sq < 0 || sq >= seqRows)
        die("rfd4p decoder: residue_type %d out of range [0, %d)", sq, seqRows);
      for (int k = 0; k < seqDim; ++k) o[3 + latent + ttDim + k] = seqTab[(size_t)sq * seqDim + k];
    }
  }
  upload(feats, buf.data(), buf.size() * 4);
}

void aeLayer(const std::string& prefix, const AeDims& ad, int layer, float* s, const float* c, size_t rows) {
  const int D = ad.D, H = ad.H, dimHead = ad.D / ad.H, C = ad.C;
  const bool ln = ad.ln;
  const std::string L = prefix + "transformer_layers." + std::to_string(layer) + ".";
  const std::string MHA = L + "mhba.mha.";
  if (rows > (size_t)LF_ATTN_MAX_N)
    die("rfd4p autoencoder: %zu rows is past this port's float32 attention (%d)", rows, LF_ATTN_MAX_N);

  float* xa = scratch<float>("dl.xa", rows * D);
  adalnRows(s, c, L + "mhba.adaln", xa, rows, D, C, ln);
  if (layer == 0 && DEC_TAP_ADA) copy(DEC_TAP_ADA, xa, rows * D * 4);
  float* nodeN = scratch<float>("dl.nodeN", rows * D);
  normRows(xa, nodeN, rows, D, M.f("w/" + MHA + "node_norm.weight"), opt(MHA + "node_norm.bias"), ln);

  float* qkv = scratch<float>("dl.qkv", rows * 3 * D);
  lin(nodeN, MHA + "to_qkv.weight", qkv, rows, D, 3 * D, opt(MHA + "to_qkv.bias"));
  float* q = scratch<float>("dl.q", rows * D);
  float* k = scratch<float>("dl.k", rows * D);
  const bool hasQkln = layer < (int)ad.layerHasQkln.size()
                           ? (ad.layerHasQkln[(size_t)layer] != 0)
                           : (M.has("w/" + MHA + "q_layer_norm.weight") && M.has("w/" + MHA + "k_layer_norm.weight"));
  if (!hasQkln) {
    copy2d(q, (size_t)D * 4, qkv, (size_t)3 * D * 4, (size_t)D * 4, rows);
    copy2d(k, (size_t)D * 4, qkv + D, (size_t)3 * D * 4, (size_t)D * 4, rows);
  } else if (ln) {
    layerNorm(qkv, q, rows, D, M.f("w/" + MHA + "q_layer_norm.weight"), opt(MHA + "q_layer_norm.bias"), 1e-5f, 3 * D, D);
    layerNorm(qkv + D, k, rows, D, M.f("w/" + MHA + "k_layer_norm.weight"), opt(MHA + "k_layer_norm.bias"), 1e-5f, 3 * D, D);
  } else {
    RfdRmsArgs rq{}; rq.x = qkv; rq.y = q; rq.w = M.f("w/" + MHA + "q_layer_norm.weight");
    rq.rows = rows; rq.C = D; rq.ldx = 3 * D; rq.ldy = D; rq.eps = 1e-5f;
    run("rfd4p_rms_norm", grid1d((rows + 7) / 8, 1), 256, rq);
    RfdRmsArgs rk = rq; rk.x = qkv + D; rk.y = k; rk.w = M.f("w/" + MHA + "k_layer_norm.weight");
    run("rfd4p_rms_norm", grid1d((rows + 7) / 8, 1), 256, rk);
  }

  float* g = scratch<float>("dl.g", rows * D);
  lin(nodeN, MHA + "to_g.weight", g, rows, D, D, opt(MHA + "to_g.bias"));

  float* ctx = scratch<float>("dl.ctx", rows * D);
  RfdAttnArgs at{};
  at.q = q; at.k = k; at.v = qkv; at.bias = nullptr; at.g = g; at.out = ctx;
  at.n = (uint)rows; at.heads = (uint)H; at.dimHead = (uint)dimHead; at.ldv = (uint)(3 * D); at.vOff = 2 * D;
  at.scale = 1.f / sqrtf((float)dimHead);
  dispatch("rfd4p_attention", &at, sizeof at, Grid{(uint32_t)rows, (uint32_t)H, 1}, 256, rows * 4, "dec_attn");

  float* attnOut = scratch<float>("dl.attnOut", rows * D);
  lin(ctx, MHA + "to_out_node.weight", attnOut, rows, D, D, opt(MHA + "to_out_node.bias"));
  if (layer == 0 && DEC_TAP_ATTN) copy(DEC_TAP_ATTN, attnOut, rows * D * 4);
  scaleAdd(s, attnOut, c, L + "mhba.scale_output", rows, D, C);

  adalnRows(s, c, L + "transition.adaln", xa, rows, D, C, ln);
  const std::string TR = L + "transition.transition";
  const int inner = (layer < (int)ad.transInnerLayer.size() && ad.transInnerLayer[(size_t)layer] > 0)
                        ? ad.transInnerLayer[(size_t)layer]
                        : (ad.transInner > 0 ? ad.transInner : ad.transExp * D);
  float* hid = scratch<float>("dl.hid", rows * 2 * (size_t)inner);
  float* gated = scratch<float>("dl.gated", rows * (size_t)inner);
  float* tr = scratch<float>("dl.tr", rows * D);
  transition(xa, tr, rows, D, inner, TR, hid, gated);
  scaleAdd(s, tr, c, L + "transition.scale_output", rows, D, C);
}

void decode(const float* feats, const int* attnIdx, int na, float* sOut, float* logits, float* coors, float* presence,
            float* sInitOut, float* perLayer) {
  const int D = DD_.D, C = DD_.C, fdim = DD_.feat;
  const std::string P = "autoencoder.decoder.";
  float* fg = scratch<float>("dec.fg", (size_t)na * fdim);
  gatherRows(feats, fg, attnIdx, na, fdim);
  float* c = scratch<float>("dec.c", (size_t)na * C);
  fill(c, 0, (size_t)na * C * 4);

  float* s = sOut;
  lin(fg, P + "init_repr_factory.linear_out.weight", s, na, fdim, D, opt(P + "init_repr_factory.linear_out.bias"));
  if (sInitOut) copy(sInitOut, s, (size_t)na * D * 4);
  for (int l = 0; l < DD_.layers; ++l) {
    aeLayer(P, DD_, l, s, c, na);
    if (perLayer) copy(perLayer + (size_t)l * na * D, s, (size_t)na * D * 4);
  }

  float* hn = scratch<float>("dec.hn", (size_t)na * D);
  struct Head { const char* name; float* out; int width; };
  const Head hs[] = {{"logit_linear", logits, DD_.types}, {"struct_linear", coors, 111},
                     {"atom_presence_linear", presence, 37}};
  for (const Head& h : hs) {
    // Stock DecoderTransformer heads always use nn.LayerNorm regardless of block norm_type.
    layerNorm(s, hn, na, D, M.f("w/" + P + h.name + ".0.weight"), opt(P + h.name + ".0.bias"));
    lin(hn, P + std::string(h.name) + ".1.weight", h.out, na, D, h.width, opt(P + h.name + ".1.bias"));
  }
}

void decoderLayerOne(int layer, float* s, const float* c, size_t rows) {
  aeLayer("autoencoder.decoder.", DD_, layer, s, c, rows);
}
