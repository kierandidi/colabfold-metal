// Pure host-side validation for BioEmu2 steered sampling & propagation options.
#pragma once

#include <cerrno>
#include <cstdlib>
#include <string>

namespace bioemu2_policy {

inline bool parseResamplingGroupSize(const char* raw, int& out, std::string& err) {
  if (!raw || !*raw || raw[0] < '0' || raw[0] > '9') {
    err = std::string("--resampling-group-size expects an integer in [2, 100000], got '") + (raw ? raw : "") + "'";
    return false;
  }
  errno = 0;
  char* end = nullptr;
  long long v = std::strtoll(raw, &end, 10);
  if (errno == ERANGE || end == raw || *end != '\0' || v < 2 || v > 100000) {
    err = std::string("--resampling-group-size expects an integer in [2, 100000], got '") + raw + "'";
    return false;
  }
  out = (int)v;
  return true;
}

inline bool checkSteeredSamplerConfig(const std::string& sampler, int samples, int resamplingGroupSize,
                                      std::string& err, bool allowFkc = false) {
  if (sampler == "edm_fkc" && !allowFkc) {
    err = "BioEmu2's edm_fkc takes the potentials' gradient back through the denoiser, which this port does not have "
          "(cuda/bioemu2's vjp.cuh): edm, edm_gd or edm_fk here";
    return false;
  }
  if (sampler != "edm" && sampler != "edm_gd" && sampler != "edm_fk" && sampler != "edm_fkc") {
    err = allowFkc ? "BioEmu2 sampler " + sampler + ": edm, edm_gd, edm_fk or edm_fkc"
                   : "BioEmu2 sampler " + sampler + ": edm, edm_gd or edm_fk";
    return false;
  }
  if (resamplingGroupSize < 0 || resamplingGroupSize == 1 || resamplingGroupSize > 100000) {
    err = "--resampling-group-size expects an integer in [2, 100000], got " + std::to_string(resamplingGroupSize);
    return false;
  }
  const bool isResampling = (sampler == "edm_fk" || sampler == "edm_fkc");
  if (resamplingGroupSize > 0 && !isResampling) {
    err = std::string("--resampling-group-size is only supported with ") +
          (allowFkc ? "edm_fk or edm_fkc" : "edm_fk") + ", not " + sampler;
    return false;
  }
  if (resamplingGroupSize > 0 && samples > 0 && isResampling && samples % resamplingGroupSize != 0) {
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
