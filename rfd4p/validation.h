// Pure-C++ input validation and RAII buffer cleanup helpers for the RFD4-Proteina port.
// Kept free of Metal / Objective-C++ dependencies so host unit tests can exercise the exact production checks.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace rfd4p_val {

inline bool checkedMul(size_t a, size_t b, size_t& out) noexcept {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
  out = a * b;
  return true;
}

inline bool checkedAdd(size_t a, size_t b, size_t& out) noexcept {
  if (b > std::numeric_limits<size_t>::max() - a) return false;
  out = a + b;
  return true;
}

inline bool checkTensorLen(bool present, size_t actual, size_t expected) noexcept {
  return present && actual == expected;
}

// Pair distance bin span written by `rfd4p_pair_dists`, which divides by (distDim - 2) and writes
// `pair[r * stride + distOff + k]` for `0 <= k < distDim`.
inline bool validDistSpan(int pairDim, int distOff, int distDim, double distMin, double distMax) noexcept {
  if (pairDim <= 0 || distOff < 0 || distDim < 3) return false;
  if (distOff > pairDim || distDim > pairDim - distOff) return false;
  if (!std::isfinite(distMin) || !std::isfinite(distMax) || distMin > distMax) return false;
  const double kFloatMax = (double)std::numeric_limits<float>::max();
  if (distMin < -kFloatMax || distMax > kFloatMax) return false;
  const float fmin = (float)distMin, fmax = (float)distMax;
  if (!std::isfinite(fmin) || !std::isfinite(fmax) || !std::isfinite(fmax - fmin) || fmin > fmax)
    return false;
  return true;
}

// Chirality sequence-feature span (18 columns at `chirOff`) and frame table dimensions.
inline bool validChiralSpan(int seqDim, int chirOff, int frameWidth, int n) noexcept {
  if (n <= 0 || seqDim < 18 || chirOff < 0 || chirOff > seqDim - 18 || frameWidth <= 2) return false;
  size_t owners = 0, frames = 0, chir = 0;
  if (!checkedMul((size_t)n, 6, owners)) return false;
  if (!checkedMul(owners, (size_t)frameWidth, frames)) return false;
  if (!checkedMul((size_t)n, 18, chir)) return false;
  return true;
}

// Validate `alignChirality` tables and every referenced origin, neighbour, and owner index.
// `-1` is the documented sentinel for an inactive frame, unused neighbour slot, or unowned slot;
// any other negative index or index >= bound is refused loudly rather than silently skipped.
inline bool validateChiralInputs(int n, int frameWidth, const float* caNm, const float* chirClean,
                                 size_t chirCleanLen, const int* frames, size_t framesLen, const int* owners,
                                 size_t ownersLen, const float* pad, const float* out, std::string& err) {
  constexpr int S = 6;
  constexpr int W = 18;
  if (n <= 0 || frameWidth <= 2) {
    err = "invalid n=" + std::to_string(n) + " frameWidth=" + std::to_string(frameWidth);
    return false;
  }
  size_t needOwners = 0, needFrames = 0, needChir = 0;
  if (!checkedMul((size_t)n, S, needOwners) || !checkedMul(needOwners, (size_t)frameWidth, needFrames) ||
      !checkedMul((size_t)n, W, needChir)) {
    err = "frame table size overflow (n=" + std::to_string(n) + " frameWidth=" + std::to_string(frameWidth) + ")";
    return false;
  }
  if (!caNm || !chirClean || !frames || !owners || !pad || !out) {
    err = "null pointer passed to alignChirality";
    return false;
  }
  if (chirCleanLen < needChir || framesLen < needFrames || ownersLen < needOwners) {
    err = "short buffer (chir=" + std::to_string(chirCleanLen) + " need=" + std::to_string(needChir) +
          ", frames=" + std::to_string(framesLen) + " need=" + std::to_string(needFrames) +
          ", owners=" + std::to_string(ownersLen) + " need=" + std::to_string(needOwners) + ")";
    return false;
  }
  const int K = frameWidth - 2;
  for (int ci = 0; ci < n; ++ci) {
    if (pad[ci] == 0.f) continue;
    for (int b = 0; b < S; ++b) {
      const size_t fr = ((size_t)ci * S + (size_t)b) * (size_t)frameWidth;
      const int o0 = frames[fr];
      if (o0 == -1) continue;
      if (o0 < 0 || o0 >= n) {
        err = "frame (" + std::to_string(ci) + "," + std::to_string(b) + ") origin0=" + std::to_string(o0) +
              " out of range [0, " + std::to_string(n) + ")";
        return false;
      }
      const int o1 = frames[fr + 1];
      if (o1 < 0 || o1 >= n) {
        err = "frame (" + std::to_string(ci) + "," + std::to_string(b) + ") origin1=" + std::to_string(o1) +
              " out of range [0, " + std::to_string(n) + ")";
        return false;
      }
      for (int k = 0; k < K; ++k) {
        const int nb = frames[fr + 2 + (size_t)k];
        if (nb == -1) continue;
        if (nb < 0 || nb >= n) {
          err = "frame (" + std::to_string(ci) + "," + std::to_string(b) + ") neighbour[" + std::to_string(k) +
                "]=" + std::to_string(nb) + " out of range [0, " + std::to_string(n) + ")";
          return false;
        }
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int s = 0; s < S; ++s) {
      const int owner = owners[(size_t)i * S + (size_t)s];
      if (owner == -1) continue;
      if (owner < 0 || (size_t)owner >= needOwners) {
        err = "slot (" + std::to_string(i) + "," + std::to_string(s) + ") owner=" + std::to_string(owner) +
              " out of range [0, " + std::to_string(needOwners) + ")";
        return false;
      }
    }
  }
  return true;
}

inline bool validateAttnIdx(const int* attnIdx, int na, int n, bool allowEmpty, std::string& err) {
  if (n <= 0) {
    err = "invalid token count n=" + std::to_string(n);
    return false;
  }
  if (na < 0 || (!allowEmpty && na == 0) || na > n) {
    err = "invalid attended row count na=" + std::to_string(na) + " for n=" + std::to_string(n);
    return false;
  }
  if (na == 0) return true;
  if (!attnIdx) {
    err = "null attnIdx with na=" + std::to_string(na);
    return false;
  }
  std::vector<uint8_t> seen((size_t)n, 0);
  for (int k = 0; k < na; ++k) {
    const int idx = attnIdx[k];
    if (idx < 0 || idx >= n) {
      err = "attnIdx[" + std::to_string(k) + "]=" + std::to_string(idx) + " out of range [0, " +
            std::to_string(n) + ")";
      return false;
    }
    if (seen[(size_t)idx]) {
      err = "duplicate attnIdx[" + std::to_string(k) + "]=" + std::to_string(idx);
      return false;
    }
    seen[(size_t)idx] = 1;
  }
  return true;
}

inline bool validateIndexRange(const int* vals, int n, int maxExclusive, const float* mask, const char* label,
                               std::string& err) {
  if (n <= 0 || maxExclusive <= 0 || !vals) {
    err = std::string(label) + ": invalid range check parameters";
    return false;
  }
  for (int i = 0; i < n; ++i) {
    if (mask && mask[i] == 0.f) continue;
    const int v = vals[i];
    if (v < 0 || v >= maxExclusive) {
      err = std::string(label) + "[" + std::to_string(i) + "]=" + std::to_string(v) + " out of range [0, " +
            std::to_string(maxExclusive) + ")";
      return false;
    }
  }
  return true;
}

inline bool validatePresentAtomRange(const int* vals, const float* atomMask, int n, int atomsPerToken,
                                     int maxExclusive, const char* label, std::string& err) {
  if (n <= 0 || atomsPerToken <= 0 || maxExclusive <= 0 || !vals || !atomMask) {
    err = std::string(label) + ": invalid atom range check parameters";
    return false;
  }
  size_t total = 0;
  if (!checkedMul((size_t)n, (size_t)atomsPerToken, total)) {
    err = std::string(label) + ": atom table size overflow";
    return false;
  }
  for (size_t at = 0; at < total; ++at) {
    if (atomMask[at] == 0.f) continue;
    const int v = vals[at];
    if (v < 0 || v >= maxExclusive) {
      err = std::string(label) + "[" + std::to_string(at) + "]=" + std::to_string(v) + " out of range [0, " +
            std::to_string(maxExclusive) + ")";
      return false;
    }
  }
  return true;
}

struct EncLayoutParams {
  int fdim = 0;
  int ttDim = 0, chDim = 0;
  int oAbs = 0, oRel = 0, oChain = 0, oBonds = 0, oElCh = 0;
  int ttRows = 0, ttEmbDim = 0;
  int elRows = 0, elDim = 0;
  int chRows = 0, chEmbDim = 0;
};

inline bool validateEncoderLayout(const EncLayoutParams& p, std::string& err) {
  if (p.fdim <= 0) {
    err = "invalid encoder feature width " + std::to_string(p.fdim);
    return false;
  }
  if (p.ttRows <= 0 || p.ttEmbDim <= 0 || p.elRows <= 0 || p.elDim <= 0 || p.chRows <= 0 || p.chEmbDim <= 0) {
    err = "invalid encoder embedding dimensions";
    return false;
  }
  if (p.elDim != 8) {
    err = "element embedding dim " + std::to_string(p.elDim) + " != 8";
    return false;
  }
  if (p.chRows < 11) {
    err = "charge embedding rows " + std::to_string(p.chRows) + " < 11";
    return false;
  }
  if (p.ttDim <= 0 || p.ttDim > p.fdim || p.ttDim != p.ttEmbDim) {
    err = "encTtDim (" + std::to_string(p.ttDim) + ") invalid for feature width (" + std::to_string(p.fdim) +
          ") and embedding width (" + std::to_string(p.ttEmbDim) + ")";
    return false;
  }
  if (p.chDim <= 0 || p.chDim != p.chEmbDim) {
    err = "encChargeDim (" + std::to_string(p.chDim) + ") != charge embedding width (" +
          std::to_string(p.chEmbDim) + ")";
    return false;
  }
  if (p.chDim > p.fdim - p.elDim) {
    err = "element+charge slot width exceeds feature width " + std::to_string(p.fdim);
    return false;
  }
  const int slot = p.elDim + p.chDim;
  if (slot > p.fdim / 37) {
    err = "element+charge block (" + std::to_string(37) + "*" + std::to_string(slot) +
          ") exceeds feature width " + std::to_string(p.fdim);
    return false;
  }
  const int elChWidth = 37 * slot;
  if (p.oAbs < 0 || p.oAbs > p.fdim - 148 || p.oRel < 0 || p.oRel > p.fdim - 148 ||
      p.oChain < 0 || p.oChain >= p.fdim || p.oBonds < 0 || p.oBonds > p.fdim - 370 ||
      p.oElCh < 0 || p.oElCh > p.fdim - elChWidth) {
    err = "feature block offsets out of bounds for width " + std::to_string(p.fdim);
    return false;
  }
  return true;
}

inline bool expectedNoiseLen(int n, int latent, int steps, size_t groupCount, bool partial, bool inverse,
                             const int* stoch, size_t& outLen) noexcept {
  outLen = 0;
  if (n <= 0 || latent <= 0 || steps <= 0 || !stoch) return false;
  if (inverse && !partial) return false;
  size_t bb = 0, ll = 0, grp = 0;
  if (!checkedMul((size_t)n, 3, bb) || !checkedMul((size_t)n, (size_t)latent, ll) ||
      !checkedMul(groupCount, 3, grp))
    return false;
  size_t total = 0;
  auto add = [&](size_t v) { return checkedAdd(total, v, total); };
  if (partial) {
    if (!add(ll) || !add(bb) || !add(ll) || !add(grp)) return false;
    if (inverse && (!add(bb) || !add(grp))) return false;
  } else {
    if (!add(bb) || !add(grp) || !add(ll)) return false;
  }
  for (int st = 0; st < steps; ++st) {
    if (stoch[(size_t)st * 2 + 0] != 0 && !add(bb)) return false;
    if (stoch[(size_t)st * 2 + 1] != 0 && !add(ll)) return false;
    if (inverse && st < steps - 1 && (!add(bb) || !add(grp))) return false;
  }
  outLen = total;
  return true;
}

// Generic RAII guard for device buffers; instantiated with `mt::release` in Metal code and with a
// mock/heap releaser in host tests.
template <class Releaser>
class BasicBufGuard {
 public:
  explicit BasicBufGuard(Releaser rel = Releaser()) : release_(std::move(rel)) {}
  BasicBufGuard(const BasicBufGuard&) = delete;
  BasicBufGuard& operator=(const BasicBufGuard&) = delete;
  BasicBufGuard(BasicBufGuard&& other) noexcept
      : ptrs_(std::move(other.ptrs_)), release_(std::move(other.release_)) {
    other.ptrs_.clear();
  }
  BasicBufGuard& operator=(BasicBufGuard&& other) noexcept {
    if (this != &other) {
      clear();
      ptrs_ = std::move(other.ptrs_);
      release_ = std::move(other.release_);
      other.ptrs_.clear();
    }
    return *this;
  }

  template <class T>
  T* track(T* p) {
    if (!p) return nullptr;
    try {
      ptrs_.push_back(p);
    } catch (...) {
      release_(p);
      throw;
    }
    return p;
  }

  void clear() noexcept {
    for (auto it = ptrs_.rbegin(); it != ptrs_.rend(); ++it) release_(*it);
    ptrs_.clear();
  }

  size_t size() const noexcept { return ptrs_.size(); }

  ~BasicBufGuard() noexcept { clear(); }

 private:
  std::vector<const void*> ptrs_;
  Releaser release_;
};

}  // namespace rfd4p_val
