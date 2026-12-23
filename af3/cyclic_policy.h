// Pure host-side Boltz-2 cyclic period resolution.
// Honors explicit batch.cyclicPeriod / batch.cyclic_period verbatim (never overriding explicit zeros),
// and otherwise infers a cyclic period only from a genuine polymer backbone terminus closure bond.
#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace af3_policy {

inline std::string decodeAtomName(const int* chars4) {
  std::string s;
  for (int c = 0; c < 4; ++c) {
    const int v = chars4[c];
    if (v > 0 && v < 95) s += (char)(v + 32);
  }
  size_t lo = 0, hi = s.size();
  while (lo < hi && s[lo] == ' ') ++lo;
  while (hi > lo && s[hi - 1] == ' ') --hi;
  return s.substr(lo, hi - lo);
}

inline std::string singleAtomTokenName(int token, int dense, const float* refMask, const int* refAtomNameChars) {
  if (!refMask || !refAtomNameChars || dense <= 0) return {};
  int liveSlot = -1;
  for (int s = 0; s < dense; ++s) {
    if (refMask[(size_t)token * dense + s] > 0.f) {
      if (liveSlot >= 0) return {};  // multi-atom residue token: atom identity of bond is ambiguous
      liveSlot = s;
    }
  }
  if (liveSlot < 0) return {};
  return decodeAtomName(refAtomNameChars + ((size_t)token * dense + liveSlot) * 4);
}

inline std::vector<float> resolveBoltz2CyclicPeriod(
    int n, const float* explicitCyclic, const float* bonds, const int* asym, const int* ri, const float* seqMask,
    const int* isLigand, const int* isDna, const int* isRna, int dense, const float* refMask,
    const int* refAtomNameChars) {
  std::vector<float> cyc((size_t)std::max(n, 0), 0.f);
  if (n <= 0) return cyc;
  if (explicitCyclic) {
    for (int i = 0; i < n; ++i) cyc[(size_t)i] = explicitCyclic[i];
    return cyc;
  }
  if (!bonds || !asym || !ri || !refMask || !refAtomNameChars || dense <= 0) return cyc;

  struct ChainSpan {
    int minRes = 1 << 30;
    int maxRes = -(1 << 30);
    bool hasLigand = false;
    bool hasNucleic = false;
    std::set<int> res;
    std::vector<int> toks;
  };
  std::map<int, ChainSpan> chains;
  for (int i = 0; i < n; ++i) {
    if (seqMask && seqMask[i] <= 0.f) continue;
    auto& cs = chains[asym[i]];
    cs.minRes = std::min(cs.minRes, ri[i]);
    cs.maxRes = std::max(cs.maxRes, ri[i]);
    if (isLigand && isLigand[i] != 0) cs.hasLigand = true;
    if ((isDna && isDna[i] != 0) || (isRna && isRna[i] != 0)) cs.hasNucleic = true;
    cs.res.insert(ri[i]);
    cs.toks.push_back(i);
  }
  for (const auto& [cid, cs] : chains) {
    (void)cid;
    const int period = (int)cs.res.size();
    if (cs.hasLigand || period <= 2) continue;
    bool closed = false;
    for (int u : cs.toks) {
      if (ri[u] != cs.minRes) continue;
      const std::string nu = singleAtomTokenName(u, dense, refMask, refAtomNameChars);
      const bool okHead = cs.hasNucleic ? (nu == "P" || nu == "O5'") : (nu == "N");
      if (!okHead) continue;
      for (int v : cs.toks) {
        if (ri[v] != cs.maxRes) continue;
        if (bonds[(size_t)u * n + v] <= 0.f && bonds[(size_t)v * n + u] <= 0.f) continue;
        const std::string nv = singleAtomTokenName(v, dense, refMask, refAtomNameChars);
        const bool okTail = cs.hasNucleic ? (nv == "O3'") : (nv == "C");
        if (okTail) {
          closed = true;
          break;
        }
      }
      if (closed) break;
    }
    if (closed) {
      for (int i : cs.toks) cyc[(size_t)i] = (float)period;
    }
  }
  return cyc;
}

}  // namespace af3_policy
