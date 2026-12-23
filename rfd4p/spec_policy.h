// Pure host-side validation of RFD4P job spec sampling parameters before featurisation.
// Shared between rfd4p/main.mm and host regression harnesses.
#pragma once

#include "policy.h"
#include "rfd4p/featurise/yaml.h"
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace rfd4p_policy {

// Validate vf_tsr parameters in a JSON/YAML job spec before invoking rfd4p::featurise::run,
// so invalid tsr_k <= 0, tsr_sigma < 0, or string-typed YAML scalars (e.g. "1e-3", ".nan", ".inf",
// "-1e-3" which featurise.cpp would silently ignore and replace with defaults) fail fast before
// buildSchedule computes gt = inf/NaN or drops user settings.
// Returns an empty string when valid (or when the spec is syntactically invalid and should be
// diagnosed by the featuriser itself).
inline std::string validateJobSpecTsrParams(const std::string& specText, const std::string& exampleId = "") {
  lf::Json parsed;
  try {
    parsed = rfd4p::yaml::parseSpec(specText);
  } catch (...) {
    return "";
  }
  if (!parsed.isObject()) return "";

  const bool flat = parsed.get("input") != nullptr || parsed.get("contig") != nullptr;
  lf::Json spec;
  if (flat) {
    spec = parsed;
  } else {
    const lf::Json* globals = parsed.get("global_args");
    if (globals && !globals->isObject()) return "";
    std::vector<std::pair<std::string, lf::Json>> examples;
    for (const auto& [k, v] : parsed.o) {
      if (k == "global_args") continue;
      if (!v.isObject()) return "";
      lf::Json merged = globals ? *globals : lf::Json{};
      merged.kind = lf::Json::Object;
      for (const auto& [ek, ev] : v.o) rfd4p::yaml::put(merged, ek, ev);
      examples.push_back({k, std::move(merged)});
    }
    if (examples.empty()) return "";
    const std::pair<std::string, lf::Json>* chosen = nullptr;
    for (const auto& e : examples) {
      if (e.first == exampleId) {
        chosen = &e;
        break;
      }
    }
    if (!exampleId.empty() && !chosen) return "";
    if (exampleId.empty() && examples.size() > 1) return "";
    spec = chosen ? chosen->second : examples[0].second;
  }

  const lf::Json* sj = spec.get("sampling");
  if (!sj || !sj->isObject()) return "";
  for (int dm = 0; dm < 2; ++dm) {
    const char* name = dm == 0 ? "bb_ca" : "local_latents";
    const lf::Json* mj = sj->get(name);
    if (!mj || !mj->isObject()) continue;
    const lf::Json* st = mj->get("simulation_step_params");
    if (!st) st = mj->get("step");
    if (!st || !st->isObject()) continue;
    std::string mode = "vf_tsr";
    double tsrK = dm == 0 ? 16.0 : 4.0;
    double tsrSigma = dm == 0 ? 3.0 : 12.0;
    if (const lf::Json* v = st->get("sampling_mode"); v && v->isString()) mode = v->s;
    if (mode != "vf_tsr") continue;
    auto readTsrField = [&](const char* key, double& out, std::string& err) -> bool {
      const lf::Json* v = st->get(key);
      if (!v || v->kind == lf::Json::Null) return true;
      if (v->isNumber()) {
        out = v->n;
        return true;
      }
      if (v->isString()) {
        err = std::string("invalid ") + name + " vf_tsr parameter " + key + " in job spec (got string \"" + v->s +
              "\"; a plain numeric literal such as 0.001 is required)";
        return false;
      }
      err = std::string("invalid ") + name + " vf_tsr parameter " + key +
            " in job spec (a plain numeric literal such as 0.001 is required)";
      return false;
    };
    std::string parseErr;
    if (!readTsrField("tsr_k", tsrK, parseErr)) return parseErr;
    if (!readTsrField("tsr_sigma", tsrSigma, parseErr)) return parseErr;
    if (!validTsrParams(tsrK, tsrSigma)) {
      char buf[256];
      std::snprintf(buf, sizeof(buf),
                    "invalid %s vf_tsr parameters in job spec (tsr_k=%g, tsr_sigma=%g; "
                    "require tsr_k > 0 and tsr_sigma >= 0)",
                    name, tsrK, tsrSigma);
      return buf;
    }
  }
  return "";
}

}  // namespace rfd4p_policy
