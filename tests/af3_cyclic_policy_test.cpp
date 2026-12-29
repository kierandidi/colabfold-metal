// Host ASan/UBSan test for Boltz-2 cyclic period inference and explicit/inferred combination.
#include "af3/cyclic_policy.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond)                                                                             \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      std::exit(1);                                                                             \
    }                                                                                           \
  } while (0)

int main() {
  // 1. 12-residue multi-atom-token Boltz-2 peptide with first-to-last bond -> period == 12.
  {
    const int n = 12;
    std::vector<int> asym(n, 1), res(n), lig(n, 0);
    for (int i = 0; i < n; ++i) res[i] = i + 1;
    std::vector<float> bonds((size_t)n * n, 0.f);
    bonds[0 * n + 11] = 1.f;
    bonds[11 * n + 0] = 1.f;
    const auto p = af3::resolveBoltz2CyclicPeriod(n, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(p.size() == (size_t)n);
    CHECK(af3::hasPositiveCyclicPeriod(p));
    for (int i = 0; i < n; ++i) CHECK(p[(size_t)i] == 12.f);
  }

  // 2. First-to-last disulfide (including atomized multi-token terminal residues, no atom-name check).
  {
    // 6-residue chain where residue 1 has 2 tokens (0, 1) and residue 6 has 2 tokens (6, 7), bonded on SG tokens (1, 7).
    const std::vector<int> asym = {1, 1, 1, 1, 1, 1, 1, 1};
    const std::vector<int> res = {1, 1, 2, 3, 4, 5, 6, 6};
    const std::vector<int> lig(8, 0);
    std::vector<float> bonds(64, 0.f);
    bonds[1 * 8 + 7] = 1.f;
    bonds[7 * 8 + 1] = 1.f;
    const auto p = af3::resolveBoltz2CyclicPeriod(8, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(af3::hasPositiveCyclicPeriod(p));
    for (float v : p) CHECK(v == 6.f);

    // Internal disulfide (residue 2 to residue 5) must NOT mark cyclic.
    std::fill(bonds.begin(), bonds.end(), 0.f);
    bonds[2 * 8 + 5] = 1.f;
    bonds[5 * 8 + 2] = 1.f;
    const auto pInternal = af3::resolveBoltz2CyclicPeriod(8, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(!af3::hasPositiveCyclicPeriod(pInternal));
    for (float v : pInternal) CHECK(v == 0.f);
  }

  // 3. Chains with <= 2 residues are NOT cyclic even when first and last residues are bonded (including gapped numbering).
  {
    const std::vector<int> asym = {1, 1};
    const std::vector<int> res = {1, 7};
    const std::vector<int> lig = {0, 0};
    std::vector<float> bonds = {0.f, 1.f, 1.f, 0.f};
    const auto p2 = af3::resolveBoltz2CyclicPeriod(2, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(!af3::hasPositiveCyclicPeriod(p2));
    CHECK(p2[0] == 0.f && p2[1] == 0.f);

    // Single residue with self-bond is NOT cyclic.
    const std::vector<int> asym1 = {1}, res1 = {1}, lig1 = {0};
    const std::vector<float> bonds1 = {1.f};
    const auto p1 = af3::resolveBoltz2CyclicPeriod(1, asym1.data(), res1.data(), lig1.data(), bonds1.data(), nullptr);
    CHECK(!af3::hasPositiveCyclicPeriod(p1));
    CHECK(p1[0] == 0.f);
  }

  // 4. Inter-chain bond (and ligand ring) must NOT mark chains cyclic.
  {
    // Two 4-residue chains (asym 1 and asym 2) plus a 4-atom ligand chain (asym 3).
    const std::vector<int> asym = {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    const std::vector<int> res = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
    const std::vector<int> lig = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1};
    const int n = 12;
    std::vector<float> bonds((size_t)n * n, 0.f);
    // Inter-chain bond between chain 1 first (0) and chain 2 last (7), plus chain 1 last (3) and chain 2 first (4).
    bonds[0 * n + 7] = bonds[7 * n + 0] = 1.f;
    bonds[3 * n + 4] = bonds[4 * n + 3] = 1.f;
    // Ligand ring closure between first (8) and last (11).
    bonds[8 * n + 11] = bonds[11 * n + 8] = 1.f;
    const auto p = af3::resolveBoltz2CyclicPeriod(n, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(!af3::hasPositiveCyclicPeriod(p));
    for (float v : p) CHECK(v == 0.f);
  }

  // 5. Explicit cyclic period combines elementwise via max(explicit, inferred).
  {
    // Chain 1: 4 residues with first-to-last bond (inferred = 4); explicit = {0, 3, 4, 9}.
    // Chain 2: 4 residues with no bond (inferred = 0); explicit = {7, 0, -2, 5}.
    const std::vector<int> asym = {1, 1, 1, 1, 2, 2, 2, 2};
    const std::vector<int> res = {1, 2, 3, 4, 1, 2, 3, 4};
    const std::vector<int> lig(8, 0);
    const std::vector<int> explicitCyc = {0, 3, 4, 9, 7, 0, -2, 5};
    std::vector<float> bonds(64, 0.f);
    bonds[0 * 8 + 3] = bonds[3 * 8 + 0] = 1.f;
    const auto p = af3::resolveBoltz2CyclicPeriod(8, asym.data(), res.data(), lig.data(), bonds.data(), explicitCyc.data());
    CHECK(af3::hasPositiveCyclicPeriod(p));
    const std::vector<float> want = {4.f, 4.f, 4.f, 9.f, 7.f, 0.f, 0.f, 5.f};
    CHECK(p == want);
  }

  // 6. Gapped cyclic chain: 6 residues numbered {1, 2, 3, 5, 6, 7} bonded 1-7 -> full span 7.f (not 6.f).
  {
    const int n = 6;
    const std::vector<int> asym(n, 1), res = {1, 2, 3, 5, 6, 7}, lig(n, 0);
    std::vector<float> bonds((size_t)n * n, 0.f);
    bonds[0 * n + (n - 1)] = 1.f;
    const auto p = af3::resolveBoltz2CyclicPeriod(n, asym.data(), res.data(), lig.data(), bonds.data(), nullptr);
    CHECK(af3::hasPositiveCyclicPeriod(p));
    CHECK(p == std::vector<float>(n, 7.f));
  }

  // 7. Affinity-cropped linear chain with internal disulfide at visible ends -> 0.f (no false positive),
  //    and affinity-cropped cyclic chain with explicit period 250 -> preserves 250.f.
  {
    const int n = 6;
    const std::vector<int> asym(n, 1), res = {2, 3, 4, 5, 6, 7}, lig(n, 0), full(n, 250);
    std::vector<float> bonds((size_t)n * n, 0.f);
    bonds[0 * n + (n - 1)] = bonds[(n - 1) * n + 0] = 1.f;
    const auto pLinear = af3::resolveBoltz2CyclicPeriod(n, asym.data(), res.data(), lig.data(), bonds.data(), nullptr, true);
    CHECK(!af3::hasPositiveCyclicPeriod(pLinear));
    CHECK(pLinear == std::vector<float>(n, 0.f));

    const auto pExplicit = af3::resolveBoltz2CyclicPeriod(n, asym.data(), res.data(), lig.data(), bonds.data(), full.data(), true);
    CHECK(af3::hasPositiveCyclicPeriod(pExplicit));
    CHECK(pExplicit == std::vector<float>(n, 250.f));

    std::fill(bonds.begin(), bonds.end(), 0.f);
    const auto pExplicitNoBond = af3::resolveBoltz2CyclicPeriod(n, asym.data(), res.data(), lig.data(), bonds.data(), full.data(), true);
    CHECK(pExplicitNoBond == std::vector<float>(n, 250.f));
  }

  // 8. Edge cases: tokens <= 0, null pointers, and non-protein polymer chains (e.g. RNA/DNA with isLigand == 0 or nullptr).
  {
    const auto pZero = af3::resolveBoltz2CyclicPeriod(0, nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(pZero.empty());
    CHECK(!af3::hasPositiveCyclicPeriod(pZero));

    const auto pNeg = af3::resolveBoltz2CyclicPeriod(-3, nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(pNeg.empty());

    const std::vector<int> explicitOnly = {0, 10, -1, 5};
    const auto pNullInputs = af3::resolveBoltz2CyclicPeriod(4, nullptr, nullptr, nullptr, nullptr, explicitOnly.data());
    CHECK(pNullInputs == std::vector<float>({0.f, 10.f, 0.f, 5.f}));

    // Non-protein polymer (RNA/DNA, isLigand == nullptr) with 5 residues bonded end-to-end -> cyclic period 5.f.
    const std::vector<int> asym = {2, 2, 2, 2, 2};
    const std::vector<int> res = {10, 11, 12, 13, 14};
    std::vector<float> bonds(25, 0.f);
    bonds[4 * 5 + 0] = 1.f;
    const auto pPoly = af3::resolveBoltz2CyclicPeriod(5, asym.data(), res.data(), nullptr, bonds.data(), nullptr);
    CHECK(pPoly == std::vector<float>(5, 5.f));

    // Missing bondMatrix returns zeros when explicitCyclicPeriod is also null.
    const auto pNoBonds = af3::resolveBoltz2CyclicPeriod(5, asym.data(), res.data(), nullptr, nullptr, nullptr);
    CHECK(pNoBonds == std::vector<float>(5, 0.f));
  }

  std::printf("af3_cyclic_policy_test: PASS\n");
  return 0;
}
