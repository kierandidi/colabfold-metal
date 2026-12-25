// Host ASan/UBSan test for Boltz-2 cyclic period resolution in af3/cyclic_policy.h.
#include "cyclic_policy.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {
void setAtomName(std::vector<int>& chars, int token, int slot, int dense, const char* name) {
  const size_t base = ((size_t)token * (size_t)dense + (size_t)slot) * 4;
  for (int c = 0; c < 4; ++c) chars[base + (size_t)c] = 0;
  for (int c = 0; c < 4 && name[c]; ++c) chars[base + (size_t)c] = (int)name[c] - 32;
}
}  // namespace

int main() {
  // 1. Explicit batch.cyclicPeriod is honored verbatim, including explicit zeros even if bonds exist.
  {
    const int n = 4;
    const std::vector<float> explicitCyc = {0.f, 0.f, 5.f, 5.f};
    std::vector<float> bonds(n * n, 1.f);
    const std::vector<int> asym = {0, 0, 1, 1};
    const std::vector<int> ri = {0, 1, 0, 1};
    auto out = af3_policy::resolveBoltz2CyclicPeriod(
        n, explicitCyc.data(), bonds.data(), asym.data(), ri.data(), nullptr,
        nullptr, nullptr, nullptr, 0, nullptr, nullptr);
    assert(out == explicitCyc);
  }

  // 2. Cyclic peptide with genuine N (minRes) <-> C (maxRes) head-to-tail backbone bond infers period = 4.
  {
    const int n = 4, dense = 2;
    const std::vector<int> asym = {0, 0, 0, 0};
    const std::vector<int> ri = {10, 11, 12, 13};
    const std::vector<float> seqMask = {1.f, 1.f, 1.f, 1.f};
    std::vector<float> bonds(n * n, 0.f);
    bonds[0 * n + 3] = 1.f;
    std::vector<float> refMask(n * dense, 0.f);
    std::vector<int> chars(n * dense * 4, 0);
    for (int t = 0; t < n; ++t) refMask[t * dense + 0] = 1.f;
    setAtomName(chars, 0, 0, dense, "N");
    setAtomName(chars, 1, 0, dense, "CA");
    setAtomName(chars, 2, 0, dense, "CA");
    setAtomName(chars, 3, 0, dense, "C");

    auto out = af3_policy::resolveBoltz2CyclicPeriod(
        n, nullptr, bonds.data(), asym.data(), ri.data(), seqMask.data(),
        nullptr, nullptr, nullptr, dense, refMask.data(), chars.data());
    for (float v : out) assert(std::abs(v - 4.f) < 1e-6f);
  }

  // 3. Side-chain disulfide bond (SG <-> SG) between termini must NOT be mistaken for backbone cyclization.
  {
    const int n = 4, dense = 2;
    const std::vector<int> asym = {0, 0, 0, 0};
    const std::vector<int> ri = {0, 1, 2, 3};
    std::vector<float> bonds(n * n, 0.f);
    bonds[0 * n + 3] = 1.f;
    std::vector<float> refMask(n * dense, 0.f);
    std::vector<int> chars(n * dense * 4, 0);
    for (int t = 0; t < n; ++t) refMask[t * dense + 0] = 1.f;
    setAtomName(chars, 0, 0, dense, "SG");
    setAtomName(chars, 3, 0, dense, "SG");

    auto out = af3_policy::resolveBoltz2CyclicPeriod(
        n, nullptr, bonds.data(), asym.data(), ri.data(), nullptr,
        nullptr, nullptr, nullptr, dense, refMask.data(), chars.data());
    for (float v : out) assert(v == 0.f);
  }

  // 4. Multi-atom residue token is ambiguous and must NOT trigger cyclization.
  {
    const int n = 3, dense = 2;
    const std::vector<int> asym = {0, 0, 0};
    const std::vector<int> ri = {0, 1, 2};
    std::vector<float> bonds(n * n, 0.f);
    bonds[0 * n + 2] = 1.f;
    std::vector<float> refMask(n * dense, 1.f);  // 2 live atoms per token
    std::vector<int> chars(n * dense * 4, 0);
    setAtomName(chars, 0, 0, dense, "N");
    setAtomName(chars, 2, 0, dense, "C");

    auto out = af3_policy::resolveBoltz2CyclicPeriod(
        n, nullptr, bonds.data(), asym.data(), ri.data(), nullptr,
        nullptr, nullptr, nullptr, dense, refMask.data(), chars.data());
    for (float v : out) assert(v == 0.f);
  }

  // 5. Circular DNA/RNA chain with P (or O5') <-> O3' terminus bond infers period = 3.
  {
    const int n = 3, dense = 1;
    const std::vector<int> asym = {2, 2, 2};
    const std::vector<int> ri = {1, 2, 3};
    const std::vector<int> isDna = {1, 1, 1};
    std::vector<float> bonds(n * n, 0.f);
    bonds[2 * n + 0] = 1.f;  // symmetric reverse direction
    std::vector<float> refMask(n * dense, 1.f);
    std::vector<int> chars(n * dense * 4, 0);
    setAtomName(chars, 0, 0, dense, "P");
    setAtomName(chars, 1, 0, dense, "C1'");
    setAtomName(chars, 2, 0, dense, "O3'");

    auto out = af3_policy::resolveBoltz2CyclicPeriod(
        n, nullptr, bonds.data(), asym.data(), ri.data(), nullptr,
        nullptr, isDna.data(), nullptr, dense, refMask.data(), chars.data());
    for (float v : out) assert(std::abs(v - 3.f) < 1e-6f);
  }

  // 6. Chains with <= 2 residues or ligand flag are never marked cyclic.
  {
    const int n = 2, dense = 1;
    const std::vector<int> asym = {0, 0};
    const std::vector<int> ri = {0, 1};
    std::vector<float> bonds = {0.f, 1.f, 1.f, 0.f};
    std::vector<float> refMask = {1.f, 1.f};
    std::vector<int> chars(n * dense * 4, 0);
    setAtomName(chars, 0, 0, dense, "N");
    setAtomName(chars, 1, 0, dense, "C");
    auto out = af3_policy::resolveBoltz2CyclicPeriod(
        n, nullptr, bonds.data(), asym.data(), ri.data(), nullptr,
        nullptr, nullptr, nullptr, dense, refMask.data(), chars.data());
    for (float v : out) assert(v == 0.f);
  }

  printf("af3_cyclic_policy_test: PASS\n");
  return 0;
}
