// Host ASan/UBSan test for BioEmu2 steered sampling & propagation policy (bioemu2/steer_policy.h).
#include "steer_policy.h"
#include <cassert>
#include <cstdio>
#include <string>

int main() {
  std::string err;
  int gs = 0;

  // 1. Strict --resampling-group-size parsing
  assert(bioemu2_policy::parseResamplingGroupSize("4", gs, err) && gs == 4);
  assert(bioemu2_policy::parseResamplingGroupSize("1", gs, err) && gs == 1);
  assert(bioemu2_policy::parseResamplingGroupSize("100000", gs, err) && gs == 100000);
  assert(!bioemu2_policy::parseResamplingGroupSize("", gs, err));
  assert(!bioemu2_policy::parseResamplingGroupSize("0", gs, err));
  assert(!bioemu2_policy::parseResamplingGroupSize("-2", gs, err));
  assert(!bioemu2_policy::parseResamplingGroupSize("4x", gs, err));
  assert(!bioemu2_policy::parseResamplingGroupSize(" 4", gs, err));
  assert(!bioemu2_policy::parseResamplingGroupSize("100001", gs, err));
  assert(!bioemu2_policy::parseResamplingGroupSize("9999999999999999999999", gs, err));

  // 2. Resampling group size divisibility for edm_fk / edm_fkc
  assert(bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 8, 4, err));
  assert(bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 8, 0, err));
  assert(!bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 8, 3, err));
  assert(!bioemu2_policy::checkSteeredSamplerConfig("edm_fkc", 5, 2, err));
  assert(bioemu2_policy::checkSteeredSamplerConfig("edm_gd", 5, 2, err));
  assert(bioemu2_policy::checkSteeredSamplerConfig("edm", 5, 2, err));
  assert(!bioemu2_policy::checkSteeredSamplerConfig("bogus", 5, 0, err));
  assert(!bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 8, -1, err));

  // 3. Steered propagation chain validation
  assert(bioemu2_policy::checkSteeredPropagation("edm_gd", 1, err));
  assert(bioemu2_policy::checkSteeredPropagation("edm_gd", 5, err));
  assert(bioemu2_policy::checkSteeredPropagation("edm_fk", 1, err));
  assert(!bioemu2_policy::checkSteeredPropagation("edm_fk", 2, err));
  assert(!bioemu2_policy::checkSteeredPropagation("edm_fkc", 3, err));

  printf("bioemu2_steer_policy_test: PASS\n");
  return 0;
}
