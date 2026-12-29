// Host ASan/UBSan test for BioEmu2 steered sampling & propagation policy (bioemu2/steer_policy.h).
#include "steer_policy.h"
#include <cstdio>
#include <string>

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return 1;                                                                        \
    }                                                                                  \
  } while (0)

int main() {
  std::string err;
  int gs = 0;

  // 1. Strict --resampling-group-size parsing (must be integer in [2, 100000]; rejects < 2 per edm_steered.py:54)
  CHECK(bioemu2_policy::parseResamplingGroupSize("2", gs, err) && gs == 2);
  CHECK(bioemu2_policy::parseResamplingGroupSize("4", gs, err) && gs == 4);
  CHECK(bioemu2_policy::parseResamplingGroupSize("100000", gs, err) && gs == 100000);
  CHECK(!bioemu2_policy::parseResamplingGroupSize(nullptr, gs, err));
  CHECK(!bioemu2_policy::parseResamplingGroupSize("", gs, err));
  CHECK(!bioemu2_policy::parseResamplingGroupSize("0", gs, err));
  CHECK(!bioemu2_policy::parseResamplingGroupSize("1", gs, err));
  CHECK(!bioemu2_policy::parseResamplingGroupSize("-2", gs, err));
  CHECK(!bioemu2_policy::parseResamplingGroupSize("+2", gs, err));
  CHECK(!bioemu2_policy::parseResamplingGroupSize("4x", gs, err));
  CHECK(!bioemu2_policy::parseResamplingGroupSize(" 4", gs, err));
  CHECK(!bioemu2_policy::parseResamplingGroupSize("4 ", gs, err));
  CHECK(!bioemu2_policy::parseResamplingGroupSize("0x4", gs, err));
  CHECK(!bioemu2_policy::parseResamplingGroupSize("100001", gs, err));
  CHECK(!bioemu2_policy::parseResamplingGroupSize("9999999999999999999999", gs, err));

  // 2. Non-resampling samplers refuse --resampling-group-size (no policy/sampler mismatch, no ignored flag)
  CHECK(bioemu2_policy::checkSteeredSamplerConfig("edm", 5, 0, err));
  CHECK(bioemu2_policy::checkSteeredSamplerConfig("edm_gd", 5, 0, err));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm", 5, 2, err));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_gd", 5, 2, err));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_gd", 8, 4, err));

  // 3. Direct group_size outside [2, 100000] and non-dividing group sizes refused for resampling samplers
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 8, 1, err));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 8, -1, err));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 8, 100001, err));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 100001, 100001, err));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 8, 3, err));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 1, 2, err));
  CHECK(bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 8, 0, err));
  CHECK(bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 8, 4, err));
  CHECK(bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 8, 2, err));
  CHECK(bioemu2_policy::checkSteeredSamplerConfig("edm_fk", 100000, 100000, err));

  // 4. edm_fkc policy: refused when allowFkc=false (Metal), validated when allowFkc=true (CUDA)
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_fkc", 8, 0, err, false));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_fkc", 8, 4, err, false));
  CHECK(bioemu2_policy::checkSteeredSamplerConfig("edm_fkc", 8, 0, err, true));
  CHECK(bioemu2_policy::checkSteeredSamplerConfig("edm_fkc", 8, 4, err, true));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_fkc", 5, 2, err, true));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_fkc", 8, 1, err, true));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("edm_fkc", 100001, 100001, err, true));

  // 5. Unknown sampler refused
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("bogus", 5, 0, err));
  CHECK(!bioemu2_policy::checkSteeredSamplerConfig("bogus", 5, 0, err, true));

  // 6. Early propagation chain validation
  CHECK(bioemu2_policy::checkSteeredPropagation("edm", 0, err));
  CHECK(bioemu2_policy::checkSteeredPropagation("edm", 1, err));
  CHECK(bioemu2_policy::checkSteeredPropagation("edm", 5, err));
  CHECK(bioemu2_policy::checkSteeredPropagation("edm_gd", 0, err));
  CHECK(bioemu2_policy::checkSteeredPropagation("edm_gd", 1, err));
  CHECK(bioemu2_policy::checkSteeredPropagation("edm_gd", 2, err));
  CHECK(bioemu2_policy::checkSteeredPropagation("edm_gd", 5, err));
  CHECK(bioemu2_policy::checkSteeredPropagation("edm_fk", 0, err));
  CHECK(bioemu2_policy::checkSteeredPropagation("edm_fk", 1, err));
  CHECK(!bioemu2_policy::checkSteeredPropagation("edm_fk", 2, err));
  CHECK(bioemu2_policy::checkSteeredPropagation("edm_fkc", 1, err));
  CHECK(!bioemu2_policy::checkSteeredPropagation("edm_fkc", 2, err));
  CHECK(!bioemu2_policy::checkSteeredPropagation("edm_fkc", 3, err));

  std::printf("bioemu2_steer_policy_test: PASS\n");
  return 0;
}
