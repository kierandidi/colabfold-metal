// Host ASan/UBSan test for RFD4P generality policy helpers in rfd4p/policy.h.
#include "policy.h"
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

int main() {
  // 1. Legacy configless defaults vs config/manifest stock defaults
  {
    auto leg = rfd4p_policy::resolveConfigDefaults(false, false);
    assert(leg.pairWriteMode == 0u && !leg.absCoors);
    auto cfg = rfd4p_policy::resolveConfigDefaults(true, false);
    assert(cfg.pairWriteMode == 1u && cfg.absCoors);
    auto man = rfd4p_policy::resolveConfigDefaults(false, true);
    assert(man.pairWriteMode == 1u && man.absCoors);
  }

  // 2. Config feature offsets & duplicate/unknown feature rejection
  {
    auto ok = rfd4p_policy::resolveConfigOffsets(
        {"token_type", "xt_bb_ca", "xt_local_latents"}, true,
        {"bond_mask", "xt_bb_ca_pair_dists"}, true,
        /*latent=*/64, /*seqSepDim=*/32, /*distDim=*/20, 0.1, 3.0);
    assert(ok.seqError.empty() && ok.caOff == 32 && ok.latOff == 35);
    assert(ok.pairError.empty() && ok.hasDistFeat && ok.distOff == 1 && ok.distDim == 20);

    auto noDist = rfd4p_policy::resolveConfigOffsets(
        {"xt_bb_ca", "xt_local_latents"}, true,
        {"bond_mask", "bond_order"}, true, 32, 32, 30, 0.1, 3.0);
    assert(!noDist.hasDistFeat && noDist.distOff == -1 && noDist.distDim == 0);
    auto pairLay = rfd4p_policy::resolvePairDistLayout(noDist, true, 30, false, 0, true, 30);
    assert(pairLay.error.empty() && pairLay.distOff == -1 && pairLay.distDim == 0);

    auto dup = rfd4p_policy::resolveConfigOffsets(
        {"xt_bb_ca", "xt_bb_ca", "xt_local_latents"}, true, {}, false, 32, 32, 30, 0.1, 3.0);
    assert(dup.dupSeq && !dup.seqError.empty());
    auto seqLay = rfd4p_policy::resolveSeqLayout(dup, true, 0, true, 3);
    assert(!seqLay.error.empty());
  }

  // 3. Span validation (overlap, OOB, distDim < 3, chiral overflow)
  {
    assert(rfd4p_policy::validSeqSpans(35, 0, 3, 32));
    assert(!rfd4p_policy::validSeqSpans(35, 0, 2, 32));   // overlaps CA [0,3)
    assert(!rfd4p_policy::validSeqSpans(34, 0, 3, 32));   // OOB
    assert(rfd4p_policy::validDistSpan(30, 0, 0, 0.1, 3.0));   // disabled
    assert(rfd4p_policy::validDistSpan(30, 0, 30, 0.1, 3.0));
    assert(!rfd4p_policy::validDistSpan(30, 0, 2, 0.1, 3.0));  // < 3
    assert(!rfd4p_policy::validDistSpan(30, 1, 30, 0.1, 3.0)); // OOB
    assert(rfd4p_policy::validChiralSpan(64, 46, 8, 100));
    assert(!rfd4p_policy::validChiralSpan(64, 47, 8, 100));    // needs 18 cols
    assert(!rfd4p_policy::validChiralSpan(64, 0, 2, 100));     // frameWidth <= 2
  }

  // 4. Exact decimal integer metadata parsing (no IEEE-754 rounding tricks)
  {
    int v = 0;
    assert(rfd4p_policy::parseExactIntMetaString("42", v) && v == 42);
    assert(rfd4p_policy::parseExactIntMetaString("-1", v) && v == -1);
    assert(rfd4p_policy::parseExactIntMetaString("1.0", v) && v == 1);
    assert(rfd4p_policy::parseExactIntMetaString("1e2", v) && v == 100);
    assert(rfd4p_policy::parseExactIntMetaString("-2147483648", v) && v == INT_MIN);
    assert(rfd4p_policy::parseExactIntMetaString("2147483647", v) && v == INT_MAX);
    assert(!rfd4p_policy::parseExactIntMetaString("1.00000000000000001", v));
    assert(!rfd4p_policy::parseExactIntMetaString("2147483648", v));
    assert(!rfd4p_policy::parseExactIntMetaString("1x", v));
    assert(!rfd4p_policy::parseExactIntMetaString("", v));
  }

  // 5. Overflow-safe vf_tsr & simulation step coefficients
  {
    assert(rfd4p_policy::validTsrParams(16.0, 3.0));
    assert(rfd4p_policy::validTsrParams(1.0, 0.0));
    assert(!rfd4p_policy::validTsrParams(0.0, 3.0));
    assert(!rfd4p_policy::validTsrParams(16.0, -0.0));  // negative zero rejected
    assert(!rfd4p_policy::validTsrParams(16.0, -1.0));

    // Extreme sigma overflow case: K == 1, sigma = 1e145 must stay finite with r == 1
    auto c1 = rfd4p_policy::computeTsrCoefs(0, 0.99, 1.0, 1e145);
    assert(std::isfinite(c1.r) && std::abs(c1.r - 1.0) < 1e-12);
    double g1 = rfd4p_policy::scaleTsrGt(0.5, 0.99, 1.0, 1e145);
    assert(std::isfinite(g1) && std::abs(g1 - 0.5) < 1e-12);

    // Extreme K & sigma near t = 1 must stay finite and approach r = tsrK
    auto c2 = rfd4p_policy::computeTsrCoefs(0, 0.999999, 16.0, 1e200);
    assert(std::isfinite(c2.r) && std::abs(c2.r - 16.0) < 1e-9);
    double g2 = rfd4p_policy::scaleTsrGt(1.0, 0.999999, 16.0, 1e200);
    assert(std::isfinite(g2) && std::abs(g2 - 1.0 / 256.0) < 1e-12);

    // sc ODE tail preserves 1.5 endpoint score scale; dt <= 0 is an exact no-op
    auto scOde = rfd4p_policy::computeSimStepCoefs(2, false, 0.5, 0.1, 0.2, 1.0, 16.0, 3.0);
    assert(std::abs(scOde.alphaV - 0.15) < 1e-12 && scOde.sigmaEps == 0.0);
    auto noop = rfd4p_policy::computeSimStepCoefs(0, true, 0.5, 0.0, 0.2, 1.0, 16.0, 3.0);
    assert(noop.alphaX == 1.0 && noop.alphaV == 0.0 && noop.sigmaEps == 0.0);
  }

  // 6. SwiGLU shape validation
  {
    assert(rfd4p_policy::validateSwigluDims(512, 128, 128, 256, 128));
    assert(!rfd4p_policy::validateSwigluDims(511, 128, 128, 256, 128));
    assert(!rfd4p_policy::validateSwigluDims(512, 128, 128, 200, 128));
    assert(!rfd4p_policy::validateSwigluDims(512, 64, 128, 256, 128));
  }

  printf("rfd4p_policy_test: PASS\n");
  return 0;
}
