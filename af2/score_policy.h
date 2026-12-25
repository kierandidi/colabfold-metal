// Pure host-side AF2 scoring and live-residue policy helpers.
// Shared between af2/main.mm and host regression harnesses.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace af2_policy {

inline double meanPlddtOf(const std::vector<float>& plddt, const std::vector<float>& seqMask) {
  double sum = 0.0, w = 0.0;
  for (size_t i = 0; i < plddt.size(); ++i)
    if (seqMask[i] > 0.f) { sum += plddt[i] * seqMask[i]; w += seqMask[i]; }
  return w > 0.0 ? sum / w : 0.0;
}

inline double tmScore(const float* tm, int L, const std::vector<int>& asym,
                      const std::vector<float>& seqMask, bool interface) {
  double best = 0.0;
  for (int i = 0; i < L; ++i) {
    if (seqMask[(size_t)i] <= 0.f) continue;
    double sum = 0.0, n = 0.0;
    for (int j = 0; j < L; ++j) {
      if (seqMask[(size_t)j] <= 0.f) continue;
      if (interface && asym[(size_t)i] == asym[(size_t)j]) continue;
      const double w = (double)seqMask[(size_t)j];
      sum += (double)tm[(size_t)i * (size_t)L + (size_t)j] * w;
      n += w;
    }
    if (n > 0.0) best = std::max(best, sum / (n + 1e-8));
  }
  return best;
}

inline int firstLiveAsymOf(const std::vector<int>& asym, const std::vector<float>& seqMask) {
  bool found = false;
  int best = 0;
  for (size_t i = 0; i < asym.size(); ++i) {
    if (i < seqMask.size() && seqMask[i] <= 0.f) continue;
    if (!found || asym[i] < best) { best = asym[i]; found = true; }
  }
  return found ? best : (asym.empty() ? 0 : *std::min_element(asym.begin(), asym.end()));
}

}  // namespace af2_policy
