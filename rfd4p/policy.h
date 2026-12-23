// Pure host-side RFD4P configuration, span validation, and schedule helpers.
// Shared between weights.mm, sampler.mm, and host regression harnesses.
#pragma once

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
  int caOff = 0;
  int latOff = 3;
  std::string seqError;

  bool hasFeatsPair = false;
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
    int off = 0;
    for (const std::string& f : featsSeq) {
      if (f == "xt_bb_ca" && o.caOff < 0) o.caOff = off;
      if (f == "xt_local_latents" && o.latOff < 0) o.latOff = off;
      const int d = seqFeatureDim(f, latent);
      if (d < 0) {
        if (o.caOff < 0 || o.latOff < 0) {
          o.seqError = "unknown sequence feature '" + f + "' before xt_bb_ca/xt_local_latents";
          break;
        }
        break;
      }
      off += d;
    }
    if (o.seqError.empty() && (o.caOff < 0 || o.latOff < 0))
      o.seqError = "feats_seq is missing xt_bb_ca or xt_local_latents";
  }
  if (hasFeatsPair) {
    o.hasDistFeat = false;
    o.distOff = -1;
    int off = 0;
    for (const std::string& f : featsPair) {
      if (f == "xt_bb_ca_pair_dists" || f == "ca_coors_nm_pair_dists") {
        o.hasDistFeat = true;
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
    if (!o.hasDistFeat && o.pairError.empty()) {
      o.distOff = 0;
      o.distDim = 0;
    }
  }
  return o;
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

inline bool validDistSpan(int pairDim, int distOff, int distDim, float distMin, float distMax) {
  if (distDim == 0) return true;
  if (pairDim <= 0 || distDim < 2 || distOff < 0) return false;
  if (!std::isfinite(distMin) || !std::isfinite(distMax) || distMax < distMin) return false;
  const size_t pDim = (size_t)pairDim;
  const size_t d0 = (size_t)distOff;
  const size_t dLen = (size_t)distDim;
  if (d0 > pDim || pDim - d0 < dLen) return false;
  return true;
}

inline uint32_t pairDistBin(float d, uint32_t dim, float dmin, float dmax) {
  const uint32_t limits = dim > 0u ? dim - 1u : 0u;
  uint32_t bin = 0u;
  if (dim == 2u) {
    bin = dmin < d ? 1u : 0u;
  } else if (dim > 2u) {
    const float step = (dmax - dmin) / (float)(dim - 2u);
    while (bin < limits && dmin + step * (float)bin < d) bin += 1u;
  }
  return bin;
}

struct TsrStepCoefs {
  double r = 1.0;
  double oneMinusR = 0.0;
  double vsCoef = 0.0;
};

// Compute vf_tsr coefficients in double precision without Inf/NaN near t -> 1.
inline TsrStepCoefs computeTsrCoefs(int mode, double t, double tsrK, double tsrSigma) {
  if (mode != 0) return {};
  const double oneMinusT = 1.0 - t;
  if (oneMinusT <= 1e-12) {
    const double r = tsrK;
    const double oneMinusR = 1.0 - tsrK;
    return {r, oneMinusR, t != 0.0 ? oneMinusR / t : 0.0};
  }
  const double ratio = t / oneMinusT;
  const double A = ratio * ratio * tsrSigma * tsrSigma;
  double r, oneMinusR;
  if (!std::isfinite(A) || A > 1e150) {
    r = tsrK;
    oneMinusR = 1.0 - tsrK;
  } else {
    const double denom = A / tsrK + 1.0;
    r = (A + 1.0) / denom;
    oneMinusR = A * (1.0 - tsrK) / tsrK / denom;
  }
  return {r, oneMinusR, t != 0.0 ? oneMinusR / t : 0.0};
}

inline bool validateSwigluDims(int swRows, int swCols, int loRows, int loCols, int expectedDim) {
  if (expectedDim <= 0 || swRows <= 0 || (swRows & 1) != 0 || loCols <= 0) return false;
  return swRows == 2 * loCols && swCols == expectedDim && loRows == expectedDim;
}

}  // namespace rfd4p_policy
