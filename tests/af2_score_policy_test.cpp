// Host ASan/UBSan test for AF2 masked-residue scoring and live-chain policy helpers.
#include "score_policy.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
  // 1. tmScore ignores masked (seqMask <= 0) padding residues for both pTM and ipTM.
  {
    // 4 residues: 0 (chain 1, live), 1 (chain 2, live), 2 (chain 1, padded), 3 (chain 3, padded).
    const int L = 4;
    const std::vector<int> asym = {1, 2, 1, 3};
    const std::vector<float> seqMask = {1.f, 1.f, 0.f, 0.f};
    // Put huge poison values on padded rows/cols; live entries are known constants.
    std::vector<float> tm(L * L, 999.f);
    tm[0 * L + 0] = 0.8f;
    tm[0 * L + 1] = 0.4f;
    tm[1 * L + 0] = 0.6f;
    tm[1 * L + 1] = 0.9f;

    const double ptm = af2_policy::tmScore(tm.data(), L, asym, seqMask, false);
    // Row 0 live mean = (0.8 + 0.4) / 2 = 0.6; Row 1 live mean = (0.6 + 0.9) / 2 = 0.75.
    assert(std::abs(ptm - 0.75) < 1e-6);

    const double iptm = af2_policy::tmScore(tm.data(), L, asym, seqMask, true);
    // Row 0 cross-chain live = 0.4; Row 1 cross-chain live = 0.6.
    assert(std::abs(iptm - 0.6) < 1e-6);
  }

  // 2. All-masked input returns 0.0 without NaN or division by zero.
  {
    const std::vector<int> asym = {1, 2};
    const std::vector<float> seqMask = {0.f, 0.f};
    const std::vector<float> tm = {0.5f, 0.5f, 0.5f, 0.5f};
    assert(af2_policy::tmScore(tm.data(), 2, asym, seqMask, false) == 0.0);
    assert(af2_policy::tmScore(tm.data(), 2, asym, seqMask, true) == 0.0);
  }

  // 3. firstLiveAsymOf skips masked leading/trailing residues with smaller asym_id.
  {
    const std::vector<int> asym = {0, 3, 2, 1};
    const std::vector<float> seqMask = {0.f, 1.f, 1.f, 0.f};
    assert(af2_policy::firstLiveAsymOf(asym, seqMask) == 2);
  }

  // 4. firstLiveAsymOf fallback when all residues are masked or empty.
  {
    assert(af2_policy::firstLiveAsymOf({5, 2, 7}, {0.f, 0.f, 0.f}) == 2);
    assert(af2_policy::firstLiveAsymOf({}, {}) == 0);
  }

  // 5. meanPlddtOf averages only live residues weighted by seqMask.
  {
    const std::vector<float> plddt = {80.f, 90.f, 0.f, 100.f};
    const std::vector<float> seqMask = {1.f, 1.f, 0.f, 0.f};
    assert(std::abs(af2_policy::meanPlddtOf(plddt, seqMask) - 85.0) < 1e-6);
    assert(af2_policy::meanPlddtOf(plddt, {0.f, 0.f, 0.f, 0.f}) == 0.0);
  }

  printf("af2_score_policy_test: PASS\n");
  return 0;
}
