// Pure host-side RFD4P configuration, span validation, and schedule helpers.
// Shared between weights.mm, sampler.mm, ops.mm, and host regression harnesses.
#pragma once

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rfd4p_policy {

struct ConfigDefaults {
  uint32_t pairWriteMode = 0u;  // 0: hadamard, 1: outer sum
  bool absCoors = false;        // false: CA-relative, true: absolute nm
};

// When both config.json and manifest.json are absent (legacy configless bundle),
// preserve legacy defaults (hadamard pair_write, CA-relative decoder coords).
// When config.json (or a manifest bundle) is present, use stock defaults when keys are omitted.
inline ConfigDefaults resolveConfigDefaults(bool hasConfig, bool hasManifest) {
  const bool legacyConfigless = !hasConfig && !hasManifest;
  return ConfigDefaults{legacyConfigless ? 0u : 1u, !legacyConfigless};
}

inline int seqFeatureDim(const std::string& f, int latent) {
  if (f == "xt_bb_ca") return 3;
  if (f == "xt_local_latents") return latent > 0 ? latent : 32;
  if (f == "token_type") return 32;
  if (f == "sequence_probabilities") return 2 * 28;
  if (f == "cond_a37coors_nm" || f == "cond_a37coors_internal_nm") return 148;
  if (f == "rasa_binned") return 37;
  if (f == "secondary_structure") return 16;
  if (f == "hbond_modernized" || f == "pication") return 74;
  if (f == "pistack" || f == "saltbridge" || f == "hydrophobic" || f == "metal_coord" ||
      f == "hotspot" || f == "coord_group_seq")
    return 37;
  if (f == "na_ss_state") return 2;
  if (f == "atom_charge" || f == "atomic_element") return 16;
  if (f == "chirality") return 18;
  if (f == "chain_centroid_xyz") return 3;
  return -1;
}

inline int pairFeatureDim(const std::string& f, int seqSepDim, int distDim) {
  if (f == "xt_bb_ca_pair_dists" || f == "ca_coors_nm_pair_dists") return distDim;
  if (f == "bond_mask" || f == "is_aromatic" || f == "canonical_polymer_ordering" ||
      f == "index_group_pair" || f == "molecule_idx_pair" || f == "molecule_entity_pair")
    return 1;
  if (f == "bond_order") return 5;
  if (f == "token_bond_path_length") return seqSepDim;
  if (f == "na_ss_pair") return 2;
  return -1;
}

struct ConfigOffsets {
  bool hasFeatsSeq = false;
  bool dupSeq = false;
  int caOff = 0;
  int latOff = 3;
  std::string seqError;

  bool hasFeatsPair = false;
  bool dupPair = false;
  bool hasDistFeat = true;
  int distOff = 0;
  int distDim = 30;
  double distMin = 0.1;
  double distMax = 3.0;
  std::string pairError;
};

inline ConfigOffsets resolveConfigOffsets(const std::vector<std::string>& featsSeq, bool hasFeatsSeq,
                                          const std::vector<std::string>& featsPair, bool hasFeatsPair,
                                          int latent, int seqSepDim, int distDim, double distMin, double distMax) {
  ConfigOffsets o{};
  o.hasFeatsSeq = hasFeatsSeq;
  o.hasFeatsPair = hasFeatsPair;
  o.distDim = distDim;
  o.distMin = distMin;
  o.distMax = distMax;
  if (hasFeatsSeq) {
    o.caOff = -1;
    o.latOff = -1;
    int caCount = 0, latCount = 0, chirCount = 0, grpCount = 0;
    for (const std::string& f : featsSeq) {
      if (f == "xt_bb_ca") ++caCount;
      if (f == "xt_local_latents") ++latCount;
      if (f == "chirality") ++chirCount;
      if (f == "coord_group_seq") ++grpCount;
    }
    if (caCount > 1) {
      o.dupSeq = true;
      o.seqError = "duplicate moving sequence feature 'xt_bb_ca'";
    } else if (latCount > 1) {
      o.dupSeq = true;
      o.seqError = "duplicate moving sequence feature 'xt_local_latents'";
    } else if (chirCount > 1) {
      o.dupSeq = true;
      o.seqError = "duplicate moving sequence feature 'chirality'";
    } else if (grpCount > 1) {
      o.dupSeq = true;
      o.seqError = "duplicate moving sequence feature 'coord_group_seq'";
    } else if (caCount == 0 || latCount == 0) {
      o.seqError = "feats_seq is missing xt_bb_ca or xt_local_latents";
    } else {
      int off = 0;
      for (const std::string& f : featsSeq) {
        if (f == "xt_bb_ca") o.caOff = off;
        if (f == "xt_local_latents") o.latOff = off;
        if (o.caOff >= 0 && o.latOff >= 0) break;
        const int d = seqFeatureDim(f, latent);
        if (d < 0) {
          o.seqError = "unknown sequence feature '" + f + "' before xt_bb_ca/xt_local_latents";
          break;
        }
        off += d;
      }
    }
  }
  if (hasFeatsPair) {
    o.hasDistFeat = false;
    o.distOff = -1;
    int distCount = 0;
    for (const std::string& f : featsPair) {
      if (f == "xt_bb_ca_pair_dists" || f == "ca_coors_nm_pair_dists") ++distCount;
    }
    if (distCount > 1) {
      o.dupPair = true;
      o.hasDistFeat = true;
      o.pairError = "duplicate moving pair feature 'xt_bb_ca_pair_dists'";
      o.distDim = 0;
    } else if (distCount == 0) {
      o.hasDistFeat = false;
      o.distOff = -1;
      o.distDim = 0;
    } else {
      o.hasDistFeat = true;
      int off = 0;
      for (const std::string& f : featsPair) {
        if (f == "xt_bb_ca_pair_dists" || f == "ca_coors_nm_pair_dists") {
          o.distOff = off;
          break;
        }
        const int d = pairFeatureDim(f, seqSepDim, distDim);
        if (d < 0) {
          o.pairError = "unknown pair feature '" + f + "' before xt_bb_ca_pair_dists";
          break;
        }
        off += d;
      }
    }
  }
  return o;
}

struct SeqLayout {
  int caOff = 0;
  int latOff = 3;
  std::string error;
};

inline SeqLayout resolveSeqLayout(const ConfigOffsets& cfg,
                                  bool hasMetaCaOff, int metaCaOff,
                                  bool hasMetaLatOff, int metaLatOff) {
  SeqLayout out{};
  if (cfg.hasFeatsSeq && cfg.dupSeq) {
    out.error = cfg.seqError;
    return out;
  }
  if (hasMetaCaOff) {
    out.caOff = metaCaOff;
  } else if (cfg.hasFeatsSeq) {
    if (!cfg.seqError.empty()) {
      out.error = cfg.seqError;
      return out;
    }
    out.caOff = cfg.caOff;
  }
  if (hasMetaLatOff) {
    out.latOff = metaLatOff;
  } else if (cfg.hasFeatsSeq) {
    if (!cfg.seqError.empty()) {
      out.error = cfg.seqError;
      return out;
    }
    out.latOff = cfg.latOff;
  }
  return out;
}

struct PairDistLayout {
  int distOff = -1;
  int distDim = 0;
  std::string error;
};

// When config.json explicitly provides feats_pair_repr without xt_bb_ca_pair_dists,
// disable dynamic pair distance updates (distOff = -1, distDim = 0) even if the input
// blob carries a default meta/distDim = 30.
inline PairDistLayout resolvePairDistLayout(const ConfigOffsets& cfg, bool cfgHasDistDim, int cfgDistDim,
                                            bool hasMetaDistOff, int metaDistOff,
                                            bool hasMetaDistDim, int metaDistDim) {
  PairDistLayout out{};
  if (cfg.hasFeatsPair) {
    if (cfg.dupPair) {
      out.error = cfg.pairError;
      return out;
    }
    if (!cfg.hasDistFeat) {
      out.distOff = -1;
      out.distDim = 0;
      return out;
    }
    if (hasMetaDistOff) {
      if (metaDistOff < 0) {
        out.error = "negative meta/distOff while xt_bb_ca_pair_dists is present in feats_pair_repr";
        return out;
      }
      out.distOff = metaDistOff;
    } else {
      if (!cfg.pairError.empty() || cfg.distOff < 0) {
        out.error = !cfg.pairError.empty() ? cfg.pairError
                                           : "unresolved xt_bb_ca_pair_dists offset in feats_pair_repr";
        return out;
      }
      out.distOff = cfg.distOff;
    }
    out.distDim = hasMetaDistDim ? metaDistDim : cfg.distDim;
    return out;
  }
  out.distOff = hasMetaDistOff ? metaDistOff : 0;
  out.distDim = hasMetaDistDim ? metaDistDim : (cfgHasDistDim ? cfgDistDim : 30);
  return out;
}

inline bool validSeqSpans(int seqDim, int caOff, int latOff, int latent) {
  if (seqDim <= 0 || latent <= 0 || caOff < 0 || latOff < 0) return false;
  const size_t sDim = (size_t)seqDim;
  const size_t c0 = (size_t)caOff;
  const size_t l0 = (size_t)latOff;
  const size_t lLen = (size_t)latent;
  if (c0 > sDim || sDim - c0 < 3u) return false;
  if (l0 > sDim || sDim - l0 < lLen) return false;
  const size_t c1 = c0 + 3u;
  const size_t l1 = l0 + lLen;
  if (c0 < l1 && l0 < c1) return false;
  return true;
}

// distDim == 0 disables dynamic pair distance updates. When enabled, stock/producer
// limits[k] = float(dmin + (dmax - dmin) * k / (distDim - 2)) requires distDim >= 3.
inline bool validDistSpan(int pairDim, int distOff, int distDim, double distMin, double distMax) {
  if (distDim == 0) return true;
  if (pairDim <= 0 || distDim < 3 || distOff < 0) return false;
  if (!std::isfinite(distMin) || !std::isfinite(distMax) || distMax < distMin) return false;
  const size_t pDim = (size_t)pairDim;
  const size_t d0 = (size_t)distOff;
  const size_t dLen = (size_t)distDim;
  if (d0 > pDim || pDim - d0 < dLen) return false;
  return true;
}

inline bool validChiralSpan(int seqDim, int chirOff, int frameWidth, size_t n) {
  if (seqDim <= 0 || chirOff < 0 || frameWidth <= 2 || n == 0u) return false;
  const size_t sDim = (size_t)seqDim;
  const size_t c0 = (size_t)chirOff;
  if (c0 > sDim || sDim - c0 < 18u) return false;
  if (n > SIZE_MAX / 6u) return false;
  if ((size_t)frameWidth > SIZE_MAX / (n * 6u)) return false;
  return true;
}

// Match cpp/rfd4p/featurise/featurise.cpp:637-638 bit-for-bit by computing each
// bin edge in double precision before narrowing to float.
inline std::vector<float> pairDistLimits(int dim, double dmin, double dmax) {
  if (dim < 3) return {};
  std::vector<float> limits((size_t)(dim - 1));
  for (int k = 0; k < dim - 1; ++k) {
    limits[(size_t)k] = (float)(dmin + (dmax - dmin) * (double)k / (double)(dim - 2));
  }
  return limits;
}

inline uint32_t pairDistBin(float d, uint32_t dim, double dmin, double dmax) {
  if (dim < 3u) return 0u;
  const std::vector<float> limits = pairDistLimits((int)dim, dmin, dmax);
  uint32_t bin = 0u;
  while (bin < limits.size() && limits[bin] < d) bin += 1u;
  return bin;
}

inline bool parseExactIntMeta(double v, int& out) {
  if (!std::isfinite(v) || std::floor(v) != v) return false;
  if (v < (double)INT_MIN || v > (double)INT_MAX) return false;
  out = (int)v;
  return true;
}

// Validate a raw decimal metadata token (with optional decimal point and base-10 exponent)
// as an exact mathematical integer in [INT_MIN, INT_MAX] without IEEE-754 double rounding:
// rejects "1.00000000000000001" and "1x" while accepting "1", "-1", "1.0", "1e2", "0".
inline bool parseExactIntMetaString(const std::string& raw, int& out) {
  if (raw.empty()) return false;
  size_t i = 0;
  bool neg = false;
  if (raw[i] == '+' || raw[i] == '-') {
    neg = raw[i] == '-';
    ++i;
  }
  const size_t intStart = i;
  while (i < raw.size() && std::isdigit((unsigned char)raw[i])) ++i;
  const size_t intLen = i - intStart;
  size_t fracStart = i, fracLen = 0;
  if (i < raw.size() && raw[i] == '.') {
    ++i;
    fracStart = i;
    while (i < raw.size() && std::isdigit((unsigned char)raw[i])) ++i;
    fracLen = i - fracStart;
  }
  if (intLen == 0u && fracLen == 0u) return false;
  int64_t expVal = 0;
  if (i < raw.size() && (raw[i] == 'e' || raw[i] == 'E')) {
    ++i;
    bool expNeg = false;
    if (i < raw.size() && (raw[i] == '+' || raw[i] == '-')) {
      expNeg = raw[i] == '-';
      ++i;
    }
    const size_t expStart = i;
    constexpr int64_t kMaxExp = 1000000000000000LL;  // 1e15
    while (i < raw.size() && std::isdigit((unsigned char)raw[i])) {
      if (expVal < kMaxExp) expVal = expVal * 10 + (int64_t)(raw[i] - '0');
      ++i;
    }
    if (i == expStart) return false;
    if (expNeg) expVal = -expVal;
  }
  if (i != raw.size()) return false;

  std::string digits;
  digits.reserve(intLen + fracLen);
  digits.append(raw, intStart, intLen);
  digits.append(raw, fracStart, fracLen);
  size_t firstNz = digits.size();
  size_t lastNz = 0u;
  for (size_t k = 0; k < digits.size(); ++k) {
    if (digits[k] != '0') {
      if (firstNz == digits.size()) firstNz = k;
      lastNz = k;
    }
  }
  if (firstNz == digits.size()) {
    out = 0;
    return true;
  }
  const int64_t minPow = (int64_t)intLen - 1 - (int64_t)lastNz + expVal;
  if (minPow < 0) return false;
  const int64_t maxPow = (int64_t)intLen - 1 - (int64_t)firstNz + expVal;
  if (maxPow > 9) return false;

  const uint64_t limit = neg ? ((uint64_t)INT_MAX + 1u) : (uint64_t)INT_MAX;
  uint64_t mag = 0u;
  for (size_t k = firstNz; k <= lastNz; ++k) {
    mag = mag * 10u + (uint64_t)(digits[k] - '0');
    if (mag > limit) return false;
  }
  for (int64_t p = 0; p < minPow; ++p) {
    if (mag > limit / 10u) return false;
    mag *= 10u;
  }
  if (mag > limit) return false;
  if (neg) out = (mag == (uint64_t)INT_MAX + 1u) ? INT_MIN : -(int)mag;
  else out = (int)mag;
  return true;
}

inline bool validTsrParams(double tsrK, double tsrSigma) {
  return std::isfinite(tsrK) && tsrK > 0.0 && std::isfinite(tsrSigma) && tsrSigma >= 0.0 && !std::signbit(tsrSigma);
}

struct TsrStepCoefs {
  double r = 1.0;
  double oneMinusR = 0.0;
  double vsCoef = 0.0;
};

// Compute vf_tsr coefficients in double precision for every t < 1 without arbitrary near-1
// cutoffs or intermediate overflow: ratio = (t * tsrSigma) / (1 - t), A = ratio * ratio.
// Normalizing by max(A, tsrK) avoids dividing by tsrK == 0 and avoids A * tsrK overflow while
// keeping full 53-bit precision across tiny A and large tsrK.
inline TsrStepCoefs computeTsrCoefs(int mode, double t, double tsrK, double tsrSigma) {
  if (mode != 0) return {};
  if (!std::isfinite(t) || !std::isfinite(tsrK) || !std::isfinite(tsrSigma) || tsrK < 0.0 || tsrSigma < 0.0)
    return {};
  if (tsrSigma == 0.0 || tsrK == 1.0) return {};
  const double oneMinusT = 1.0 - t;
  if (oneMinusT <= 0.0) {
    const double r = tsrK;
    const double oneMinusR = 1.0 - tsrK;
    return {r, oneMinusR, t != 0.0 ? oneMinusR / t : 0.0};
  }
  const double ratio = (t * tsrSigma) / oneMinusT;
  const double A = ratio * ratio;
  double r, oneMinusR;
  if (!std::isfinite(A)) {
    r = tsrK;
    oneMinusR = 1.0 - tsrK;
  } else if (A == 0.0) {
    r = 1.0;
    oneMinusR = 0.0;
  } else if (A <= tsrK) {
    const double a = A / tsrK;
    const double denom = a + 1.0;
    r = (A + 1.0) / denom;
    oneMinusR = a * (1.0 - tsrK) / denom;
  } else {
    const double u = tsrK / A;
    const double denom = 1.0 + u;
    r = (tsrK + u) / denom;
    oneMinusR = (1.0 - tsrK) / denom;
  }
  const double vsCoef = t != 0.0 ? oneMinusR / t : 0.0;
  if (!std::isfinite(r) || !std::isfinite(oneMinusR) || !std::isfinite(vsCoef)) return {};
  return {r, oneMinusR, vsCoef};
}

// Scale a base (pre-TSR) noise schedule g_t for vf_tsr using overflow-safe computeTsrCoefs:
// g_tsr(t) = baseGt / r(t)^2. Avoids schedule.h's (t * sigma / (1 - t))^2 overflow to Inf/Inf = NaN
// (including K == 1, sigma = 1e145 where r == 1 identically) and handles r^2 overflow cleanly.
inline double scaleTsrGt(double baseGt, double t, double tsrK, double tsrSigma) {
  if (!std::isfinite(baseGt) || baseGt <= 0.0) return 0.0;
  const double r = computeTsrCoefs(0, t, tsrK, tsrSigma).r;
  if (!std::isfinite(r) || r <= 0.0) return 0.0;
  const double r2 = r * r;
  const double scaled = (std::isfinite(r2) && r2 > 0.0) ? (baseGt / r2) : ((baseGt / r) / r);
  return (std::isfinite(scaled) && scaled >= 0.0) ? scaled : 0.0;
}

struct SimStepCoefs {
  double alphaX = 1.0;
  double alphaV = 0.0;
  double sigmaEps = 0.0;
};

// Precompute linear Euler(-Maruyama) update coefficients in double precision:
//   x_next = alphaX * x + alphaV * v + sigmaEps * eps
// mode: 0 = vf_tsr, 1 = vf, 2 = sc.
// Short-circuits dt <= 0 to an exact no-op, preserves the 1.5 endpoint score scale on the
// sc ODE tail, preserves exact double-precision stochastic updates for every 1 - t > 0, and
// falls back to clean finite drift only when 1 - t <= 0 or gt/scn is non-finite.
inline SimStepCoefs computeSimStepCoefs(int mode, bool stochastic, double t, double dt,
                                        double gt, double scn, double tsrK, double tsrSigma) {
  if (!std::isfinite(t) || !std::isfinite(dt) || dt <= 0.0) return {1.0, 0.0, 0.0};
  if (mode == 0 && t == 0.0) return {1.0, 0.0, 0.0};
  if (mode == 1) return {1.0, dt, 0.0};

  const double oneMinusT = 1.0 - t;
  const bool validNoise = std::isfinite(gt) && gt >= 0.0 && std::isfinite(scn) && scn >= 0.0;

  if (mode == 2) {
    if (!stochastic) {
      // sc ODE tail (t > tLimOde or t < tLimOdeBelow): stock endpoint score scale r = 1.5
      const double vsCoef = t != 0.0 ? -0.5 / t : 0.0;
      return {1.0 + vsCoef * dt, 1.5 * dt, 0.0};
    }
    if (oneMinusT <= 0.0 || !validNoise) return {1.0, dt, 0.0};
    const double gtScale = (gt * dt) / oneMinusT;
    const double alphaX = 1.0 - gtScale;
    const double alphaV = dt + t * gtScale;
    const double sigmaEps = std::sqrt(2.0 * gt * scn * dt);
    if (!std::isfinite(alphaX) || !std::isfinite(alphaV) || !std::isfinite(sigmaEps))
      return {1.0, dt, 0.0};
    return {alphaX, alphaV, sigmaEps};
  }

  // mode == 0 (vf_tsr)
  const TsrStepCoefs tsr = computeTsrCoefs(0, t, tsrK, tsrSigma);
  const double odeAlphaX = 1.0 + tsr.vsCoef * dt;
  const double odeAlphaV = tsr.r * dt;
  if (!std::isfinite(odeAlphaX) || !std::isfinite(odeAlphaV)) return {1.0, dt, 0.0};
  if (!stochastic || oneMinusT <= 0.0 || !validNoise) return {odeAlphaX, odeAlphaV, 0.0};
  const double gtScale = (gt * dt) / oneMinusT;
  const double alphaX = odeAlphaX - tsr.r * gtScale;
  const double alphaV = tsr.r * (dt + t * gtScale);
  const double sigmaEps = std::sqrt(2.0 * gt * scn * dt);
  if (!std::isfinite(alphaX) || !std::isfinite(alphaV) || !std::isfinite(sigmaEps))
    return {odeAlphaX, odeAlphaV, 0.0};
  return {alphaX, alphaV, sigmaEps};
}

inline bool validateSwigluShapes(const std::vector<int64_t>& swShape,
                                 const std::vector<int64_t>& loShape,
                                 int expectedDim) {
  if (swShape.size() != 2u || loShape.size() != 2u) return false;
  if (expectedDim <= 0) return false;
  const int64_t swRows = swShape[0], swCols = swShape[1];
  const int64_t loRows = loShape[0], loCols = loShape[1];
  if (swRows <= 0 || (swRows & 1) != 0 || loCols <= 0) return false;
  return swRows == 2 * loCols && swCols == (int64_t)expectedDim && loRows == (int64_t)expectedDim;
}

inline bool validateSwigluDims(int swRows, int swCols, int loRows, int loCols, int expectedDim) {
  return validateSwigluShapes({swRows, swCols}, {loRows, loCols}, expectedDim);
}

}  // namespace rfd4p_policy
