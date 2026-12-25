// Pure host-side validation for BioEmu2 steered sampling & propagation options.
#pragma once

#include <cerrno>
#include <cstdlib>
#include <string>

namespace bioemu2_policy {

inline bool parseResamplingGroupSize(const char* raw, int& out, std::string& err) {
  if (!raw || !*raw || raw[0] == ' ' || raw[0] == '\t' || raw[0] == '+' || raw[0] == '-') {
    err = std::string("--resampling-group-size expects an integer in [1, 100000], got '") + (raw ? raw : "") + "'";
    return false;
  }
  errno = 0;
  char* end = nullptr;
  long long v = std::strtoll(raw, &end, 10);
  if (errno == ERANGE || end == raw || *end != '\0' || v < 1 || v > 100000) {
    err = std::string("--resampling-group-size expects an integer in [1, 100000], got '") + raw + "'";
    return false;
  }
  out = (int)v;
  return true;
}

inline bool checkSteeredSamplerConfig(const std::string& sampler, int samples, int resamplingGroupSize,
                                      std::string& err) {
  if (sampler != "edm" && sampler != "edm_gd" && sampler != "edm_fk" && sampler != "edm_fkc") {
    err = "BioEmu2 sampler " + sampler + ": edm, edm_gd, edm_fk or edm_fkc";
    return false;
  }
  if (resamplingGroupSize < 0) {
    err = "invalid --resampling-group-size";
    return false;
  }
  if (resamplingGroupSize > 0 && samples > 0 && (sampler == "edm_fk" || sampler == "edm_fkc") &&
      samples % resamplingGroupSize != 0) {
    err = "--resampling-group-size=" + std::to_string(resamplingGroupSize) + " must divide --samples=" +
          std::to_string(samples);
    return false;
  }
  return true;
}

inline bool checkSteeredPropagation(const std::string& sampler, int chain, std::string& err) {
  if (chain > 1 && (sampler == "edm_fk" || sampler == "edm_fkc")) {
    err = "BioEmu2 multi-step propagation does not support resampling samplers (" + sampler +
          "); use edm or edm_gd";
    return false;
  }
  return true;
}

}  // namespace bioemu2_policy
