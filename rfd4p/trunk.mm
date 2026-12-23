// The trunk's initial products: the conditioning row, the single track's start, and the pair track's.
//
// `cpu/rfd4p/reference.js`'s `forwardTrunkCpu` is the spec, op for op:
//   c      = transition_c_2(transition_c_1(cond_factory(cond features)))
//   s_init = init_repr_factory(sequence features)
//   z_init = AdaLN(RMSNorm_ln_out(pair_repr_builder(pair features)), RMSNorm_ln_out(cond_factory(pair cond)))
//
// 🔴 NO MASKS, AND THAT IS THE INFERENCE PATH RATHER THAN A SHORTCUT: one design is generated at a time with no
// padding, so the padding mask is all ones and every row is real. webgpu/rfd4p/trunk.js says the same in its header
// and its kernels apply none either; the emit masks belong to the sampler's output, not here.
#include "rfd4p.h"
#include <cmath>

// 🔴 THE FUSED GATED ADD IS SILENTLY DROPPED FOR SOME SHAPES, which cost an hour and a wrong structure. core
// chooses its epilogue by the output width (and the operands' alignment): at `out` a multiple of 128 it applies
// `pair += aux * sigmoid(X W)`, and at 33489 it ran the PLAIN product instead and said so only in the profile's
// kernel name (`e0` where the working calls read `e128`). So the gate was never applied, the structure was
// wrong, and it was slower than what it replaced. Every call here goes through this check, which refuses rather
// than letting a future width lose its gate in silence.
static bool fusedGateFits(int out) { return out == 64 || out % 128 == 0; }
static bool flashAttnFits(int dimHead) {
  return dimHead == 8 || dimHead == 16 || dimHead == 24 || dimHead == 32 || dimHead == 48 || dimHead == 64;
}

void condC(const float* condFeats, float* c, size_t rows) {
  const int C = D_.C;
  const int inner1 = D_.condInner1 > 0 ? D_.condInner1 : (D_.condInner > 0 ? D_.condInner : D_.condExp * C);
  const int inner2 = D_.condInner2 > 0 ? D_.condInner2 : inner1;
  const int maxInner = std::max(inner1, inner2);
  float* tmp = scratch<float>("c.tmp", rows * C);
  float* hid = scratch<float>("c.hid", rows * 2 * (size_t)maxInner);
  float* gated = scratch<float>("c.gated", rows * (size_t)maxInner);
  lin(condFeats, "nn.cond_factory.linear_out.weight", c, rows, D_.condDim, C, opt("nn.cond_factory.linear_out.bias"));
  transition(c, tmp, rows, C, inner1, "nn.transition_c_1", hid, gated);
  transition(tmp, c, rows, C, inner2, "nn.transition_c_2", hid, gated);
}

void initSingle(const float* seqFeats, float* sInit) {
  lin(seqFeats, "nn.init_repr_factory.linear_out.weight", sInit, D_.n, D_.seqDim, D_.D,
      opt("nn.init_repr_factory.linear_out.bias"));
}

void initPair(const float* pairFeats, const float* pairCondFeats, Z zInit) {
  const int P = D_.P, C = D_.C;
  if (P <= 0 || !zInit.any()) return;
  const bool ln = D_.ln;
  const size_t nn = (size_t)D_.n * D_.n;
  const std::string PB = "nn.pair_repr_builder.";

  // the pair features projected, then its own optional norm (`ln_out`)
  float* raw = scratch<float>("z.raw", nn * P);
  lin(pairFeats, PB + "init_repr_factory.linear_out.weight", raw, nn, D_.pairDim, P,
      opt(PB + "init_repr_factory.linear_out.bias"));
  float* normed = raw;
  if (M.has("w/" + PB + "init_repr_factory.ln_out.weight")) {
    normed = scratch<float>("z.normed", nn * P);
    normRows(raw, normed, nn, P, M.f("w/" + PB + "init_repr_factory.ln_out.weight"),
             opt(PB + "init_repr_factory.ln_out.bias"), ln);
  }
  if (!D_.hasPairCond) {
    if (zInit.h) toHalf(normed, zInit.h, nn * P);
    else copy(zInit.f, normed, nn * P * 4);
    return;
  }

  // the pair conditioning: ONE row, projected and normed, then its own norm inside the AdaLN
  float* zc = scratch<float>("z.cond", C);
  lin(pairCondFeats, PB + "cond_factory.linear_out.weight", zc, 1, D_.pairCondDim, C,
      opt(PB + "cond_factory.linear_out.bias"));
  float* zcn = zc;
  if (M.has("w/" + PB + "cond_factory.ln_out.weight")) {
    zcn = scratch<float>("z.condn", C);
    normRows(zc, zcn, 1, C, M.f("w/" + PB + "cond_factory.ln_out.weight"), opt(PB + "cond_factory.ln_out.bias"), ln);
  }
  float* zcn2 = scratch<float>("z.condn2", C);
  normRows(zcn, zcn2, 1, C, M.f("w/" + PB + "adaln.norm_cond.weight"), opt(PB + "adaln.norm_cond.bias"), ln);

  // gamma (with its optional bias) and beta, one row each, broadcast over every pair row by the kernel
  float* gamma = scratch<float>("z.gamma", P);
  float* beta = scratch<float>("z.beta", P);
  lin(zcn2, PB + "adaln.to_gamma.0.weight", gamma, 1, C, P, opt(PB + "adaln.to_gamma.0.bias"));
  lin(zcn2, PB + "adaln.to_beta.weight", beta, 1, C, P, opt(PB + "adaln.to_beta.bias"));

  RfdAdalnArgs a{};
  a.x = normed; a.y = zInit.f; a.yh = zInit.h; a.gamma = gamma; a.beta = beta;
  a.rows = nn; a.C = P; a.eps = 1e-5f; a.ln = ln ? 1u : 0u;
  run("rfd4p_adaln_bcast", grid1d((nn + 7) / 8, 1), 256, a);
}

void tokenLayer(int layer, float* s, Z z, const float* c, const half* cH, const float* gb) {
  const int n = D_.n, D = D_.D, P = D_.P, H = D_.H, dimHead = D_.D / D_.H;
  const bool ln = D_.ln;
  const size_t nn = (size_t)n * n;
  const std::string L = "nn.transformer_layers." + std::to_string(layer) + ".";
  const std::string MHA = L + "mhba.mha.";
  if (n > LF_ATTN_MAX_N) die("rfd4p: %d tokens is past this port's float32 attention (%d)", n, LF_ATTN_MAX_N);
  const bool hasQkln = layer < (int)D_.layerHasQkln.size() ? (D_.layerHasQkln[(size_t)layer] != 0) : D_.useQkln;
  const bool hasPairBias = P > 0 && z.any() &&
                           (layer < (int)D_.layerHasPairBias.size() ? (D_.layerHasPairBias[(size_t)layer] != 0)
                                                                    : M.has("w/" + MHA + "to_bias.weight"));
  const bool hasPairBiasB = layer < (int)D_.layerHasPairBiasB.size()
                                ? (D_.layerHasPairBiasB[(size_t)layer] != 0)
                                : (M.has("w/" + MHA + "pair_norm.bias") || M.has("w/" + MHA + "to_bias.bias"));
  const bool fastHalfAttn = HALF && !ln && (!hasPairBias || z.h != nullptr) && flashAttnFits(dimHead) &&
                            (!hasPairBias || !hasPairBiasB);

  // ---- 1. the pair-biased gated attention, under its adaLN and output scale
  float* xa = scratch<float>("tl.xa", (size_t)n * D);
  if (gb) adalnPre(s, gb, layer, 0, D_.layers, xa, n, D, nullptr, ln);
  else adalnRows(s, c, L + "mhba.adaln", xa, n, D, 0, ln);
  float* nodeN = fastHalfAttn ? nullptr : scratch<float>("tl.nodeN", (size_t)n * D);
  half* nodeNh = fastHalfAttn ? scratch<half>("tl.nodeNh", (size_t)n * D) : nullptr;
  if (fastHalfAttn) {
    normRowsH(xa, nodeNh, n, D, M.f("w/" + MHA + "node_norm.weight"), opt(MHA + "node_norm.bias"), false);
  } else {
    normRows(xa, nodeN, n, D, M.f("w/" + MHA + "node_norm.weight"), opt(MHA + "node_norm.bias"), ln);
  }

  half* qkvg = fastHalfAttn ? scratch<half>("tl.qkvg", (size_t)n * 4 * D) : nullptr;
  float* qkv = fastHalfAttn ? nullptr : scratch<float>("tl.qkv", (size_t)n * 3 * D);
  float* q = nullptr;
  float* k = nullptr;
  float* g = nullptr;
  if (fastHalfAttn) {
    {
      Gemm g2{};
      g2.X = nodeNh; g2.tx = F16;
      g2.W = weightStack(MHA + "qkvg", {MHA + "to_qkv.weight", MHA + "to_g.weight"});
      g2.tw = F16; g2.transW = true;
      g2.Y = qkvg; g2.ty = F16;
      g2.rows = (size_t)n; g2.in = D; g2.out = 4 * D;
      g2.bias = biasStack(MHA + "qkvg", {MHA + "to_qkv.bias", MHA + "to_g.bias"});
      g2.tbias = F32; g2.half = true;
      g2.label = "to_qkv+to_g";
      gemm(g2);
    }
    if (hasQkln) {
      RfdRms2Args rqk{};
      rqk.xh = qkvg; rqk.yh = qkvg;
      rqk.w1 = M.f("w/" + MHA + "q_layer_norm.weight");
      rqk.w2 = M.f("w/" + MHA + "k_layer_norm.weight");
      rqk.rows = (size_t)n; rqk.C = (uint)D; rqk.ld = (uint)(4 * D); rqk.eps = 1e-5f; rqk.off2 = (size_t)D;
      run("rfd4p_rms_norm2", grid1d((size_t)(2 * n + 7) / 8, 1), 256, rqk);
    }
  } else {
    lin(nodeN, MHA + "to_qkv.weight", qkv, n, D, 3 * D, opt(MHA + "to_qkv.bias"));
    q = scratch<float>("tl.q", (size_t)n * D);
    k = scratch<float>("tl.k", (size_t)n * D);
    if (!hasQkln) {
      copy2d(q, (size_t)D * 4, qkv, (size_t)3 * D * 4, (size_t)D * 4, (size_t)n);
      copy2d(k, (size_t)D * 4, qkv + D, (size_t)3 * D * 4, (size_t)D * 4, (size_t)n);
    } else if (ln) {
      layerNorm(qkv, q, n, D, M.f("w/" + MHA + "q_layer_norm.weight"), opt(MHA + "q_layer_norm.bias"), 1e-5f, 3 * D, D);
      layerNorm(qkv + D, k, n, D, M.f("w/" + MHA + "k_layer_norm.weight"), opt(MHA + "k_layer_norm.bias"), 1e-5f, 3 * D, D);
    } else {
      RfdRmsArgs rq{}; rq.x = qkv; rq.y = q; rq.w = M.f("w/" + MHA + "q_layer_norm.weight");
      rq.rows = n; rq.C = D; rq.ldx = 3 * D; rq.ldy = D; rq.eps = 1e-5f;
      run("rfd4p_rms_norm", grid1d((size_t)(n + 7) / 8, 1), 256, rq);
      RfdRmsArgs rk = rq; rk.x = qkv + D; rk.y = k; rk.w = M.f("w/" + MHA + "k_layer_norm.weight");
      run("rfd4p_rms_norm", grid1d((size_t)(n + 7) / 8, 1), 256, rk);
    }
    g = scratch<float>("tl.g", (size_t)n * D);
    lin(nodeN, MHA + "to_g.weight", g, n, D, D, opt(MHA + "to_g.bias"));
  }

  float* bias = (hasPairBias && !fastHalfAttn) ? scratch<float>("tl.bias", nn * H) : nullptr;
  half* biasH = (hasPairBias && fastHalfAttn) ? scratch<half>("tl.biasH", (size_t)H * nn) : nullptr;
  if (hasPairBias && fastHalfAttn) {
    float* inv = scratch<float>("tl.rmsInv", nn);
    RfdRmsInvArgs ri{};
    ri.x = z.f; ri.xh = z.h; ri.inv = inv; ri.rows = nn; ri.C = (uint)P; ri.eps = 1e-5f;
    run("rfd4p_rms_inv", grid1d((nn + 7) / 8, 1), 256, ri);
    Gemm gb2{};
    gb2.X = weightTimesNorm(MHA + "to_bias", MHA + "to_bias.weight", MHA + "pair_norm.weight", H, P);
    gb2.tx = F16;
    gb2.W = z.h; gb2.tw = F16; gb2.transW = true;
    gb2.Y = biasH; gb2.ty = F16;
    gb2.rows = (size_t)H; gb2.in = P; gb2.out = nn;
    gb2.alpha = (float)M_LOG2E; gb2.half = true; gb2.accFloat = true;
    gb2.label = "to_bias (head-major, log2, norm folded)";
    gemm(gb2);
    RfdBiasScaleArgs bs{};
    bs.bias = biasH; bs.inv = inv; bs.rows = nn; bs.heads = (uint)H;
    run1d("rfd4p_bias_scale", (size_t)H * nn, bs);
  } else if (hasPairBias) {
    float* zn = scratch<float>("tl.zn", nn * P);
    const float* zf = z.f;
    if (!zf) {
      float* ztmp = scratch<float>("tl.zf", nn * P);
      toFloat(z.h, ztmp, nn * P);
      zf = ztmp;
    }
    normRows(zf, zn, nn, P, M.f("w/" + MHA + "pair_norm.weight"), opt(MHA + "pair_norm.bias"), ln);
    lin(zn, MHA + "to_bias.weight", bias, nn, P, H, opt(MHA + "to_bias.bias"));
  }

  float* ctx = fastHalfAttn ? nullptr : scratch<float>("tl.ctx", (size_t)n * D);
  half* ctxH = fastHalfAttn ? scratch<half>("tl.ctxH", (size_t)n * D) : nullptr;
  if (fastHalfAttn) {
    Attention A{};
    A.qkvg = qkvg; A.out = ctxH; A.n = n; A.heads = H; A.D = dimHead; A.rows = 1;
    A.scale = 1.f / sqrtf((float)dimHead);
    A.bias = biasH; A.biasStride = hasPairBias ? n : 0;
    attention(A);
  } else {
    RfdAttnArgs at{};
    at.q = q; at.k = k; at.v = qkv; at.bias = bias; at.g = g; at.out = ctx; at.outH = nullptr;
    at.n = (uint)n; at.heads = (uint)H; at.dimHead = (uint)dimHead; at.ldv = (uint)(3 * D); at.vOff = 2 * D;
    at.scale = 1.f / sqrtf((float)dimHead);
    dispatch("rfd4p_attention", &at, sizeof at, Grid{(uint32_t)n, (uint32_t)H, 1}, 256, (size_t)n * 4, "rfd4p_attn");
  }

  if (fastHalfAttn && cH && fusedGateFits(D)) {
    half* attnOut = scratch<half>("tl.attnOutH", (size_t)n * D);
    linH(ctxH, MHA + "to_out_node.weight", attnOut, n, D, D, opt(MHA + "to_out_node.bias"));
    gemmGatedAdd(cH, weightT(L + "mhba.scale_output.to_adaln_zero_gamma.0.weight"), attnOut, s, n, D_.C, D,
                 opt(L + "mhba.scale_output.to_adaln_zero_gamma.0.bias"));
  } else if (fastHalfAttn) {
    float* attnOut = scratch<float>("tl.attnOut", (size_t)n * D);
    linHF(ctxH, MHA + "to_out_node.weight", attnOut, n, D, D, opt(MHA + "to_out_node.bias"));
    scaleAdd(s, attnOut, c, L + "mhba.scale_output", n, D);
  } else {
    float* attnOut = scratch<float>("tl.attnOut", (size_t)n * D);
    lin(ctx, MHA + "to_out_node.weight", attnOut, n, D, D, opt(MHA + "to_out_node.bias"));
    scaleAdd(s, attnOut, c, L + "mhba.scale_output", n, D);
  }

  // ---- 2. the SwiGLU transition, under its own adaLN and output scale
  const std::string TR = L + "transition.transition";
  const int inner = (layer < (int)D_.transInnerLayer.size() && D_.transInnerLayer[(size_t)layer] > 0)
                        ? D_.transInnerLayer[(size_t)layer]
                        : (D_.transInner > 0 ? D_.transInner : D_.transExp * D);
  if (HALF) {
    half* xah = scratch<half>("tl.xah", (size_t)n * D);
    if (gb) adalnPre(s, gb, layer, 1, D_.layers, xa, n, D, xah, ln);
    else adalnRows(s, c, L + "transition.adaln", xa, n, D, 0, ln, xah);
    half* hid = scratch<half>("tl.hidh", (size_t)n * 2 * (size_t)inner);
    half* gated = scratch<half>("tl.gatedh", (size_t)n * (size_t)inner);
    half* trh = scratch<half>("tl.trh", (size_t)n * D);
    transitionH(xah, trh, n, D, inner, TR, hid, gated);
    if (cH && fusedGateFits(D)) {
      gemmGatedAdd(cH, weightT(L + "transition.scale_output.to_adaln_zero_gamma.0.weight"), trh, s, n, D_.C, D,
                   opt(L + "transition.scale_output.to_adaln_zero_gamma.0.bias"));
    } else {
      float* tr = scratch<float>("tl.tr", (size_t)n * D);
      toFloat(trh, tr, (size_t)n * D);
      scaleAdd(s, tr, c, L + "transition.scale_output", n, D);
    }
  } else {
    float* tr = scratch<float>("tl.tr", (size_t)n * D);
    if (gb) adalnPre(s, gb, layer, 1, D_.layers, xa, n, D, nullptr, ln);
    else adalnRows(s, c, L + "transition.adaln", xa, n, D, 0, ln);
    float* hid = scratch<float>("tl.hid", (size_t)n * 2 * (size_t)inner);
    float* gated = scratch<float>("tl.gated", (size_t)n * (size_t)inner);
    transition(xa, tr, n, D, inner, TR, hid, gated);
    scaleAdd(s, tr, c, L + "transition.scale_output", n, D);
  }
}

// One triangle multiplication, added into `z` in place. `outgoing`: x[i][j][c] = sum_k a[i][k][c] b[j][k][c];
// incoming: x[i][j][c] = sum_k a[k][i][c] b[k][j][c] - the SAME bytes contracted with two of the GEMM's strides
// exchanged, so neither direction transposes any data.
//
// 🔴 CHANNEL-MAJOR PLANES AND ONE BATCHED GEMM, WHICH IS THE WHOLE REASON THE PAIR TRACK NEVER MATERIALISES
// O(n^3). The operands arrive as pair rows [n*n][T] and the contraction wants [T] separate [n][n] matrices, so
// `rfd4p_tri_ab` applies the gate and transposes in the same pass and `rfd4p_tri_gather` brings the result back.
//
// 🔴 AND IT HOLDS THE WHOLE PAIR TENSOR AT ONCE, which is what webgpu/rfd4p/trunk.js's `chunkPlan` exists not to
// do: T * n^2 floats is 3 MB at n = 54 and 369 MB at n = 600, times the five buffers here. The slicing goes in
// when a length needs it, with the bound measured on this machine rather than copied from the page's.
// `znPre`: the input's LayerNorm, already written by whatever produced `z` (core's gated add can emit the
// next norm as part of its epilogue). `nextScale`/`nextOffset`/`nextOut`: the norm THIS triangle's gated add
// should emit for whatever reads `z` next - returns true where it did, and the caller then skips that norm.
// 🔴 TWO OF A PAIR UPDATE'S THREE LayerNorms ARE SOMEBODY ELSE'S EPILOGUE: the outgoing triangle's add produces
// the pair track that the incoming triangle immediately norms, and the incoming one's produces what the
// transition norms. Emitting them costs the GEMM nothing and saves a pass over 25 MB each.
static bool triangle(const std::string& prefix, Z z, bool outgoing, int n, int P, int T, uint32_t triGate,
                     const half* znPre = nullptr, const float* nextScale = nullptr, const float* nextOffset = nullptr,
                     half* nextOut = nullptr) {
  const size_t nn = (size_t)n * n;
  const std::string W = "w/" + prefix + ".";

  if (HALF) {
    const float* baP = opt(prefix + ".linear_a_p.bias");
    const float* baG = opt(prefix + ".linear_a_g.bias");
    const float* bbP = opt(prefix + ".linear_b_p.bias");
    const float* bbG = opt(prefix + ".linear_b_g.bias");
    const bool anyBias = baP || baG || bbP || bbG;
    half* zn = const_cast<half*>(znPre);
    if (!zn) {
      zn = scratch<half>(outgoing ? "tri.znHo" : "tri.znHi", nn * P);
      if (z.h) layerNorm(z.h, zn, nn, P, M.f(W + "layer_norm_in.weight"), opt(prefix + ".layer_norm_in.bias"));
      else layerNorm(z.f, zn, nn, P, M.f(W + "layer_norm_in.weight"), opt(prefix + ".layer_norm_in.bias"));
    }
    half* aT = scratch<half>("tri.aTH", nn * T);
    half* bT = scratch<half>("tri.bTH", nn * T);
    if (HALF && !anyBias && triGate == 0u && triQuartersApply(T)) {
      gemmTriGate(zn, triGateWeight(prefix, T, P), triGateOnes(nn), aT, bT, 0, nn, T, nn, n, n, nullptr, true, P);
    } else {
      half* ab4 = scratch<half>("tri.ab4H", nn * 4 * T);
      {
        Gemm g{};
        g.X = weightStack(prefix, {prefix + ".linear_a_p.weight", prefix + ".linear_a_g.weight",
                                   prefix + ".linear_b_p.weight", prefix + ".linear_b_g.weight"});
        g.tx = F16;
        g.W = zn; g.tw = F16; g.transW = true;
        g.Y = ab4; g.ty = F16;
        g.rows = (size_t)4 * T; g.in = P; g.out = (int)nn;
        g.accFloat = true;
        g.label = "tri-project";
        gemm(g);
      }
      half* aP = ab4;
      half* aG = ab4 + nn * T;
      half* bP = ab4 + 2 * nn * T;
      half* bG = ab4 + 3 * nn * T;

      RfdTriAbHArgs ab{};
      ab.aP = aP; ab.aG = aG; ab.bP = bP; ab.bG = bG; ab.aT = aT; ab.bT = bT;
      ab.rows = nn; ab.T = (uint)T; ab.gate = triGate;
      ab.baP = baP; ab.baG = baG; ab.bbP = bbP; ab.bbG = bbG;
      run1d((anyBias || triGate != 0u) ? "rfd4p_tri_ab_hmb" : "rfd4p_tri_ab_hm", nn * T, ab);
    }

    half* x = scratch<half>("tri.xH", nn * T);
    Gemm g{};
    g.X = aT; g.tx = F16; g.W = bT; g.tw = F16; g.Y = x; g.ty = F16;
    g.rows = n; g.in = n; g.out = n;
    g.ldx = n; g.ldw = n; g.ldy = n;
    g.batch = T; g.sx = (int64_t)nn; g.sw = (int64_t)nn; g.sy = (int64_t)nn;
    g.transW = outgoing;
    g.transX = !outgoing;
    g.accFloat = true;
    g.label = outgoing ? "tri-out" : "tri-in";
    gemm(g);

    half* xn = scratch<half>("tri.xnH", nn * T);
    centerNorm(x, 1.f, xn, n, n, T, M.f(W + "layer_norm_out.weight"), opt(prefix + ".layer_norm_out.bias"));

    half* proj = scratch<half>("tri.projH", nn * P);
    linH(xn, prefix + ".linear_z.weight", proj, nn, T, P, opt(prefix + ".linear_z.bias"));
    if (triGate == 0u && fusedGateFits(P)) {
      if (z.h)
        return gemmGatedAdd(zn, weightT(prefix + ".linear_g.weight"), proj, z.h, nn, P, P,
                            opt(prefix + ".linear_g.bias"), nextOut, nextScale, nextOffset, 1e-5f);
      return gemmGatedAdd(zn, weightT(prefix + ".linear_g.weight"), proj, z.f, nn, P, P,
                          opt(prefix + ".linear_g.bias"), nextOut, nextScale, nextOffset, 1e-5f);
    }
    half* gateH = scratch<half>("tri.gateH", nn * P);
    linH(zn, prefix + ".linear_g.weight", gateH, nn, P, P, opt(prefix + ".linear_g.bias"));
    if (z.h) {
      RfdMulSigmoidHHArgs ms{};
      ms.x = proj; ms.g = gateH; ms.y = z.h; ms.n = nn * P; ms.gate = triGate;
      run1d("rfd4p_mul_sigmoid_hh", nn * P, ms);
    } else {
      RfdMulSigmoidHArgs ms{};
      ms.x = proj; ms.g = gateH; ms.y = z.f; ms.n = nn * P; ms.gate = triGate;
      run1d("rfd4p_mul_sigmoid_h", nn * P, ms);
    }
    return false;
  }

  float* zn = scratch<float>("tri.zn", nn * P);
  layerNorm(z.f, zn, nn, P, M.f(W + "layer_norm_in.weight"), opt(prefix + ".layer_norm_in.bias"));

  float* aP = scratch<float>("tri.aP", nn * T);
  float* aG = scratch<float>("tri.aG", nn * T);
  float* bP = scratch<float>("tri.bP", nn * T);
  float* bG = scratch<float>("tri.bG", nn * T);
  lin(zn, prefix + ".linear_a_p.weight", aP, nn, P, T, opt(prefix + ".linear_a_p.bias"));
  lin(zn, prefix + ".linear_a_g.weight", aG, nn, P, T, opt(prefix + ".linear_a_g.bias"));
  lin(zn, prefix + ".linear_b_p.weight", bP, nn, P, T, opt(prefix + ".linear_b_p.bias"));
  lin(zn, prefix + ".linear_b_g.weight", bG, nn, P, T, opt(prefix + ".linear_b_g.bias"));

  float* aT = scratch<float>("tri.aT", nn * T);
  float* bT = scratch<float>("tri.bT", nn * T);
  RfdTriAbArgs ab{};
  ab.aP = aP; ab.aG = aG; ab.bP = bP; ab.bG = bG; ab.aT = aT; ab.bT = bT;
  ab.rows = nn; ab.T = (uint)T; ab.gate = triGate;
  run1d("rfd4p_tri_ab", nn * T, ab);

  float* x = scratch<float>("tri.x", nn * T);
  Gemm g{};
  g.X = aT; g.tx = F32; g.W = bT; g.tw = F32; g.Y = x; g.ty = F32;
  g.rows = n; g.in = n; g.out = n;
  g.ldx = n; g.ldw = n; g.ldy = n;
  g.batch = T; g.sx = (int64_t)nn; g.sw = (int64_t)nn; g.sy = (int64_t)nn;
  g.transW = outgoing;
  g.transX = !outgoing;
  g.label = outgoing ? "tri-out" : "tri-in";
  gemm(g);

  float* xr = scratch<float>("tri.xr", nn * T);
  RfdTriGatherArgs ga{};
  ga.x = x; ga.out = xr; ga.rows = nn; ga.T = (uint)T;
  run1d("rfd4p_tri_gather", nn * T, ga);

  float* xn = scratch<float>("tri.xn", nn * T);
  layerNorm(xr, xn, nn, T, M.f(W + "layer_norm_out.weight"), opt(prefix + ".layer_norm_out.bias"));

  float* proj = scratch<float>("tri.proj", nn * P);
  float* gate = scratch<float>("tri.gate", nn * P);
  lin(xn, prefix + ".linear_z.weight", proj, nn, T, P, opt(prefix + ".linear_z.bias"));
  lin(zn, prefix + ".linear_g.weight", gate, nn, P, P, opt(prefix + ".linear_g.bias"));
  RfdMulSigmoidArgs ms{};
  ms.x = proj; ms.g = gate; ms.y = z.f; ms.n = nn * P; ms.gate = triGate;
  run1d("rfd4p_mul_sigmoid", nn * P, ms);
  return false;
}

void pairUpdateAt(const std::string& prefix, int layer, const float* s, Z z, int n, int D, int P, int T,
                  uint32_t pairWriteMode, uint32_t triGate, bool hasTriMult, int transHidden) {
  if (P <= 0 || !z.any()) return;
  const size_t nn = (size_t)n * n;
  const std::string Q = prefix + std::to_string(layer) + ".";

  // ---- the pair write: the single track's rows, projected once and written as an outer product or outer sum
  float* xn = scratch<float>("pu.xn", (size_t)n * D);
  layerNorm(s, xn, n, D, M.f("w/" + Q + "layer_norm_in.weight"), opt(Q + "layer_norm_in.bias"));
  float* pij = scratch<float>("pu.pij", (size_t)n * 2 * P);
  lin(xn, Q + "linear_x.weight", pij, n, D, 2 * P, opt(Q + "linear_x.bias"));
  if (z.h) {
    RfdPairWriteHArgs pw{};
    pw.pair = z.h; pw.pij = pij; pw.z = z.h; pw.rows = nn; pw.n = (uint)n; pw.P = (uint)P; pw.mode = pairWriteMode;
    dispatch("rfd4p_pair_write_h", &pw, sizeof pw, grid1d(nn, 1), 256, 0, "rfd4p_pair_write_h");
  } else {
    RfdPairWriteArgs pw{};
    pw.pair = z.f; pw.pij = pij; pw.z = z.f; pw.rows = nn; pw.n = (uint)n; pw.P = (uint)P; pw.mode = pairWriteMode;
    dispatch("rfd4p_pair_write", &pw, sizeof pw, grid1d(nn, 1), 256, 0, "rfd4p_pair_write");
  }

  const std::string TRI_IN = Q + "tri_mult_in", TR_ = Q + "transition_out.";
  half* tnBuf = HALF ? scratch<half>("pu.tnh", nn * P) : nullptr;
  bool haveTn = false;
  if (hasTriMult && T > 0) {
    half* znIn = HALF ? scratch<half>("pu.znInH", nn * P) : nullptr;
    const bool haveZnIn = triangle(Q + "tri_mult_out", z, true, n, P, T, triGate, nullptr,
                                   HALF ? M.f("w/" + TRI_IN + ".layer_norm_in.weight") : nullptr,
                                   HALF ? opt(TRI_IN + ".layer_norm_in.bias") : nullptr, znIn);
    haveTn = triangle(TRI_IN, z, false, n, P, T, triGate, haveZnIn ? znIn : nullptr,
                      HALF ? M.f("w/" + TR_ + "layer_norm.weight") : nullptr,
                      HALF ? opt(TR_ + "layer_norm.bias") : nullptr, tnBuf);
  }

  // ---- the pair transition
  const std::string TR = Q + "transition_out.";
  const int hidden = transHidden > 0 ? transHidden : (int)M.dim("w/" + TR + "linear_1.weight", 0);
  if (HALF) {
    half* tn = tnBuf;
    if (!haveTn) {
      if (z.h) layerNorm(z.h, tn, nn, P, M.f("w/" + TR + "layer_norm.weight"), opt(TR + "layer_norm.bias"));
      else layerNorm(z.f, tn, nn, P, M.f("w/" + TR + "layer_norm.weight"), opt(TR + "layer_norm.bias"));
    }
    half* h = scratch<half>("pu.hh", nn * (size_t)hidden);
    linH(tn, TR + "linear_1.weight", h, nn, P, hidden, opt(TR + "linear_1.bias"), true);
    Gemm g{};
    g.X = h; g.tx = F16; g.W = M.h("w/" + TR + "linear_2.weight"); g.tw = F16; g.transW = true;
    if (z.h) { g.Y = z.h; g.ty = F16; g.Yin = z.h; } else { g.Y = z.f; g.ty = F32; g.Yin = z.f; }
    g.beta = 1.f;
    g.rows = nn; g.in = hidden; g.out = P;
    g.bias = opt(TR + "linear_2.bias"); g.tbias = F32;
    g.label = "pair-transition-out";
    gemm(g);
    return;
  }
  float* tn = scratch<float>("pu.tn", nn * P);
  layerNorm(z.f, tn, nn, P, M.f("w/" + TR + "layer_norm.weight"), opt(TR + "layer_norm.bias"));
  float* h = scratch<float>("pu.h", nn * (size_t)hidden);
  lin(tn, TR + "linear_1.weight", h, nn, P, hidden, opt(TR + "linear_1.bias"), true);
  float* tr = scratch<float>("pu.tr", nn * P);
  lin(h, TR + "linear_2.weight", tr, nn, hidden, P, opt(TR + "linear_2.bias"));
  add(z.f, tr, nn * P);
}

void pairUpdate(int layer, const float* s, Z z) {
  const bool layerTri = (layer >= 0 && layer < (int)D_.hasTriMultLayer.size()) && D_.hasTriMultLayer[(size_t)layer] != 0;
  const int layerT = (layer >= 0 && layer < (int)D_.triMultCLayer.size()) ? D_.triMultCLayer[(size_t)layer] : 0;
  const int hidden =
      (layer >= 0 && layer < (int)D_.pairTransHiddenLayer.size()) ? D_.pairTransHiddenLayer[(size_t)layer] : 0;
  pairUpdateAt("nn.pair_update_layers.", layer, s, z, D_.n, D_.D, D_.P, layerT, D_.pairWriteMode, D_.triGate, layerTri,
               hidden);
}

void heads(const float* s, float* bbCa, float* localLatents, float* logits, float* insertion) {
  const int n = D_.n, D = D_.D;
  float* sn = scratch<float>("hd.sn", (size_t)n * D);
  struct Head { const char* prefix; float* out; int width; };
  const Head hs[] = {{"nn.ca_linear", bbCa, 3}, {"nn.local_latents_linear", localLatents, D_.latent},
                     {"nn.sequence_readout", (D_.hasSeqReadout && D_.types > 0) ? logits : nullptr, D_.types}};
  for (const Head& h : hs) {
    if (!h.out || h.width <= 0) continue;
    normRows(s, sn, n, D, M.f(std::string("w/") + h.prefix + ".0.weight"), opt(std::string(h.prefix) + ".0.bias"), D_.ln);
    lin(sn, std::string(h.prefix) + ".1.weight", h.out, n, D, h.width, opt(std::string(h.prefix) + ".1.bias"));
  }
  if (!insertion || !D_.hasInsertion) return;
  float* q = scratch<float>("hd.q", (size_t)n * D);
  float* k = scratch<float>("hd.k", (size_t)n * D);
  lin(s, "nn.insertion_q_proj.weight", q, n, D, D, opt("nn.insertion_q_proj.bias"));
  lin(s, "nn.insertion_k_proj.weight", k, n, D, D, opt("nn.insertion_k_proj.bias"));
  Gemm g{};
  g.X = q; g.tx = F32; g.W = k; g.tw = F32; g.transW = true; g.Y = insertion; g.ty = F32;
  g.rows = n; g.in = D; g.out = n; g.alpha = 1.f / sqrtf((float)D); g.label = "ins_logits";
  gemm(g);
}

void recycleIn(const float* sInit, Z zInit, float* s, Z z) {
  const int n = D_.n, D = D_.D, P = D_.P;
  const size_t nn = (size_t)n * n;
  float* sn = scratch<float>("rc.sn", (size_t)n * D);
  normRows(s, sn, n, D, M.f("w/nn.s_cycle_norm.weight"), opt("nn.s_cycle_norm.bias"), D_.ln);
  float* sd = scratch<float>("rc.sd", (size_t)n * D);
  lin(sn, "nn.s_cycle_proj.weight", sd, n, D, D, opt("nn.s_cycle_proj.bias"));
  copy(s, sInit, (size_t)n * D * 4);
  add(s, sd, (size_t)n * D);

  if (P <= 0 || !z.any()) return;
  if (!D_.hasZRecycle) {
    if (z.h) copy(z.h, zInit.h, nn * P * 2);
    else copy(z.f, zInit.f, nn * P * 4);
    return;
  }
  if (z.h) {
    half* zn = scratch<half>("rc.znH", nn * P);
    if (D_.ln) {
      layerNorm(z.h, zn, nn, P, M.f("w/nn.z_cycle_norm.weight"), opt("nn.z_cycle_norm.bias"));
    } else {
      RfdRmsArgs r{};
      r.xh = z.h; r.yh = zn; r.w = M.f("w/nn.z_cycle_norm.weight");
      r.rows = nn; r.C = P; r.eps = 1e-5f;
      run("rfd4p_rms_norm", grid1d((nn + 7) / 8, 1), 256, r);
    }
    half* zd = scratch<half>("rc.zdH", nn * P);
    linH(zn, "nn.z_cycle_proj.weight", zd, nn, P, P, opt("nn.z_cycle_proj.bias"));
    RfdAddHArgs a{};
    a.a = zInit.h; a.b = zd; a.y = z.h; a.n = nn * P;
    run1d("rfd4p_add_h", nn * P, a);
    return;
  }
  float* zn = scratch<float>("rc.zn", nn * P);
  normRows(z.f, zn, nn, P, M.f("w/nn.z_cycle_norm.weight"), opt("nn.z_cycle_norm.bias"), D_.ln);
  float* zd = scratch<float>("rc.zd", nn * P);
  lin(zn, "nn.z_cycle_proj.weight", zd, nn, P, P, opt("nn.z_cycle_proj.bias"));
  copy(z.f, zInit.f, nn * P * 4);
  add(z.f, zd, nn * P);
}

void trunkForward(const float* seqF, const float* cond0, const float* cond1, const float* pairF,
                  const float* pairCondF, int nRecycle, float* s, Z z, float* bbCa, float* latents,
                  float* logits, float* insertion) {
  const int n = D_.n;
  const size_t nn = (size_t)n * n;
  const int cycles = D_.hasRecycle ? nRecycle : 1;
  float* c = scratch<float>("tf.c", (size_t)n * D_.C);
  float* c1 = scratch<float>("tf.c1", (size_t)n * D_.C);
  float* sInit = scratch<float>("tf.sInit", (size_t)n * D_.D);
  Z zInit;
  if (D_.P > 0 && z.any()) {
    if (z.h) zInit.h = scratch<half>("tf.zInitH", nn * D_.P);
    else zInit.f = scratch<float>("tf.zInit", nn * D_.P);
  }
  condC(cond0, c, n);
  if (cycles > 1) condC(cond1, c1, n);
  initSingle(seqF, sInit);
  if (D_.P > 0 && zInit.any()) initPair(pairF, pairCondF, zInit);
  half* cH = HALF ? scratch<half>("tf.cH", (size_t)n * D_.C) : nullptr;
  half* c1H = HALF && cycles > 1 ? scratch<half>("tf.c1H", (size_t)n * D_.C) : nullptr;
  if (cH) toHalf(c, cH, (size_t)n * D_.C);
  if (c1H) toHalf(c1, c1H, (size_t)n * D_.C);
  const float* gb = precomputeCond(c, n, D_.layers, D_.D, D_.C, "nn.transformer_layers.", D_.ln);

  for (int cycle = 0; cycle < cycles; ++cycle) {
    if (D_.hasRecycle) {
      recycleIn(sInit, zInit, s, z);
    } else {
      copy(s, sInit, (size_t)n * D_.D * 4);
      if (D_.P > 0 && z.any()) {
        if (z.h) copy(z.h, zInit.h, nn * D_.P * 2);
        else copy(z.f, zInit.f, nn * D_.P * 4);
      }
    }
    const float* cc = cycle == 0 ? c : c1;
    const half* ccH = cycle == 0 ? cH : c1H;
    const float* ccGb = cycle == 0 ? gb : precomputeCond(c1, n, D_.layers, D_.D, D_.C, "nn.transformer_layers.", D_.ln);
    for (int i = 0; i < D_.layers; ++i) {
      tokenLayer(i, s, z, cc, ccH, ccGb);
      if (D_.P > 0 && i < (int)D_.hasPairUpdate.size() && D_.hasPairUpdate[(size_t)i]) pairUpdate(i, s, z);
    }
  }
  heads(s, bbCa, latents, logits, insertion);
}
