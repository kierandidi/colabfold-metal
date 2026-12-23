// af3-any-model's rfd4p/rfd4p.<storage>.bin.zst read as this port's weights - and the widths checked against it.
//
// 🔴 A WALK OF NOTHING BUT RENAMES. The blob is NVIDIA's state dict as records (converters/rfd4p.py: `a.b.weight` as
// scope `a.b`, name `weight`), so every tensor arrives under the checkpoint's own PyTorch name, `w/a.b.weight`, and
// `cpu/rfd4p/reference.js` can still be read as the spec directly. int8 by default (cpp/featurise/fetch.h), decoded on
// the device like every other model's blob.
#include "rfd4p.h"
#include "featurise/json.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <unordered_set>
#include <unistd.h>

Dims D_;
// 🔴 HALF BY DEFAULT, AND THE MEASUREMENT IS WHY. Over 54 tokens every trunk stage is within 1e-4 of the CPU
// reference on the reference's own input and the chained trunk within 1.6e-4, the designs come out with the same
// geometry (CA-CA median 3.81 A), and a generation is 3.5x faster: 12.58 s -> 3.63 s for a 60-step design, and
// 3.36 -> 1.00 s for a 183-token one. `--f32` is the exact arm and the one the oracle gate's tight bounds
// belong to; it is one flag away and the recipe in main.mm runs both.
bool HALF = true;
bool NO_INSERTION = false;

namespace {
bool CONFIG_HAS_NORM_TYPE = false;

std::string lowerAscii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) { return (char)std::tolower(ch); });
  return s;
}

bool parseNormType(const lf::Json& val, const char* where, const std::string& path, bool fallback) {
  if (val.isNull()) return fallback;
  if (!val.isString()) die("rfd4p: %s norm_type in %s must be a string", where, path.c_str());
  const std::string v = lowerAscii(val.s);
  if (v.empty()) return fallback;
  if (v == "rmsnorm" || v == "rms_norm" || v == "rms" || v.rfind("rmsnorm_", 0) == 0 || v.rfind("rms_norm_", 0) == 0)
    return false;
  if (v == "layernorm" || v == "layer_norm" || v == "ln" || v.rfind("layernorm_", 0) == 0 ||
      v.rfind("layer_norm_", 0) == 0)
    return true;
  die("rfd4p: unsupported %s norm_type '%s' in %s", where, val.s.c_str(), path.c_str());
}

int parseParamType(const lf::Json& val, const char* where, const std::string& path) {
  if (val.isNull()) return 0;
  if (!val.isString()) die("rfd4p: %s output_parameterization in %s must be a string", where, path.c_str());
  const std::string v = lowerAscii(val.s);
  if (v.empty() || v == "v" || v == "velocity") return 0;
  if (v == "x_1" || v == "x1") return 1;
  die("rfd4p: unsupported %s output_parameterization '%s' in %s", where, val.s.c_str(), path.c_str());
}

int parseConfigHeads(const lf::Json& obj, const char* where, const std::string& path) {
  const lf::Json* nh = obj.get("nheads");
  if (!nh) return 0;
  if (!nh->isNumber() || !std::isfinite(nh->n) || nh->n < 1.0 || nh->n > 1024.0 || std::floor(nh->n) != nh->n)
    die("rfd4p: invalid %s nheads in %s", where, path.c_str());
  return (int)nh->n;
}

void parseAeConfig(const lf::Json* obj, AeDims& ad, const char* where, const std::string& path) {
  ad.cfgHeads = 0;
  ad.cfgNormSet = false;
  ad.cfgLn = true;
  if (!obj) return;
  if (!obj->isObject()) die("rfd4p: %s config in %s must be a JSON object", where, path.c_str());
  ad.cfgHeads = parseConfigHeads(*obj, where, path);
  if (const lf::Json* nt = obj->get("norm_type")) {
    const bool empty = nt->isNull() || (nt->isString() && nt->s.empty());
    const bool parsed = parseNormType(*nt, where, path, true);
    if (!empty) {
      ad.cfgNormSet = true;
      ad.cfgLn = parsed;
    }
  }
}

void parseOptionalConfig(const std::string& dir, const std::string& explicitConfigPath) {
  CONFIG_HAS_NORM_TYPE = false;
  D_.ln = false;
  D_.triGate = 0;
  D_.pairWriteMode = 1;
  D_.cfgHeads = 0;
  D_.cfgBbParam = 0;
  D_.cfgLlParam = 0;
  DD_.cfgHeads = 0;
  DD_.cfgNormSet = false;
  DD_.cfgLn = true;
  DD_.absCoors = true;
  ED_.cfgHeads = 0;
  ED_.cfgNormSet = false;
  ED_.cfgLn = true;
  const bool explicitCfg = !explicitConfigPath.empty();
  const std::string path = explicitCfg ? explicitConfigPath : (dir + "/config.json");
  if (access(path.c_str(), F_OK) != 0) {
    if (explicitCfg) die("rfd4p: --config=%s not found", path.c_str());
    return;
  }
  std::ifstream in(path);
  if (!in) die("rfd4p: failed to open %s", path.c_str());
  std::ostringstream ss;
  ss << in.rdbuf();
  if (in.bad()) die("rfd4p: failed to read %s", path.c_str());
  lf::Json root;
  try {
    root = lf::parseJson(ss.str());
  } catch (const std::exception& e) {
    die("rfd4p: malformed JSON in %s: %s", path.c_str(), e.what());
  }
  if (!root.isObject()) die("rfd4p: %s root must be a JSON object", path.c_str());

  const lf::Json* cfg = root.get("config");
  if (cfg && !cfg->isObject()) die("rfd4p: config in %s must be a JSON object", path.c_str());

  // Canonical schema (cpp/rfd4p/featurise/featurise.cpp): config.nn, with fallbacks nn / model / root.
  const lf::Json* nn = (cfg ? cfg->get("nn") : nullptr);
  if (!nn) nn = root.get("nn");
  if (!nn) nn = root.get("model");
  if (!nn) nn = &root;
  if (!nn->isObject()) die("rfd4p: nn config in %s must be a JSON object", path.c_str());

  D_.cfgHeads = parseConfigHeads(*nn, "trunk", path);
  if (const lf::Json* nt = nn->get("norm_type")) {
    const bool empty = nt->isNull() || (nt->isString() && nt->s.empty());
    const bool parsed = parseNormType(*nt, "trunk", path, true);
    if (!empty) {
      CONFIG_HAS_NORM_TYPE = true;
      D_.ln = parsed;
    }
  }
  if (const lf::Json* tg = nn->get("tri_mult_gate"); !lf::Json::absent(tg)) {
    if (!tg->isString()) die("rfd4p: trunk tri_mult_gate in %s must be a string", path.c_str());
    const std::string v = lowerAscii(tg->s);
    if (v == "sigmoid") D_.triGate = 0u;
    else if (v == "silu" || v == "swish") D_.triGate = 1u;
    else die("rfd4p: unsupported tri_mult_gate '%s' in %s", tg->s.c_str(), path.c_str());
  }
  if (const lf::Json* pw = nn->get("pair_write"); !lf::Json::absent(pw)) {
    if (!pw->isString()) die("rfd4p: trunk pair_write in %s must be a string", path.c_str());
    const std::string v = lowerAscii(pw->s);
    if (v == "hadamard" || v == "mul" || v == "product") D_.pairWriteMode = 0u;
    else if (v == "outer_sum" || v == "sum" || v == "add") D_.pairWriteMode = 1u;
    else die("rfd4p: unsupported pair_write '%s' in %s", pw->s.c_str(), path.c_str());
  }
  if (const lf::Json* op = nn->get("output_parameterization"); !lf::Json::absent(op)) {
    if (op->isObject()) {
      if (const lf::Json* bb = op->get("bb_ca")) D_.cfgBbParam = parseParamType(*bb, "trunk bb_ca", path);
      if (const lf::Json* ll = op->get("local_latents")) D_.cfgLlParam = parseParamType(*ll, "trunk local_latents", path);
    } else {
      const int p = parseParamType(*op, "trunk", path);
      D_.cfgBbParam = p;
      D_.cfgLlParam = p;
    }
  }

  // Canonical autoencoder schema: config.autoencoder_config.nn_ae.{decoder,encoder}, with fallbacks.
  const lf::Json* ae = cfg ? cfg->get("autoencoder_config") : nullptr;
  if (!ae) ae = root.get("autoencoder_config");
  if (ae && !ae->isObject()) die("rfd4p: autoencoder_config in %s must be a JSON object", path.c_str());
  const lf::Json* nnAe = ae ? ae->get("nn_ae") : nullptr;
  if (!nnAe) nnAe = root.get("nn_ae");
  if (nnAe && !nnAe->isObject()) die("rfd4p: nn_ae in %s must be a JSON object", path.c_str());
  if (nnAe) {
    const lf::Json* dec = nnAe->get("decoder");
    parseAeConfig(dec, DD_, "decoder", path);
    if (dec) {
      if (const lf::Json* ac = dec->get("abs_coors"); !lf::Json::absent(ac)) {
        if (ac->kind != lf::Json::Bool) die("rfd4p: decoder abs_coors in %s must be a boolean", path.c_str());
        DD_.absCoors = ac->b;
      }
    }
    parseAeConfig(nnAe->get("encoder"), ED_, "encoder", path);
  }
}

bool shouldLoadHalf(const std::string& name, size_t n) {
  (void)n;
  if (name.size() < 7 || name.compare(name.size() - 7, 7, ".weight") != 0) return false;
  if (name.find("norm") != std::string::npos || name.find("ln_out") != std::string::npos ||
      name.find("embedding") != std::string::npos || name.find("ca_linear") != std::string::npos)
    return false;
  return true;
}
bool isAePairIndicator(const std::string& name) {
  return name.find("pair_repr_builder") != std::string::npos ||
         name.find("pair_rep_factory") != std::string::npos ||
         name.find("pair_update") != std::string::npos ||
         name.find("to_bias") != std::string::npos ||
         name.find("pair_norm") != std::string::npos ||
         name.find("pair_to_single") != std::string::npos;
}
}  // namespace

void loadWeights(const std::string& dir, const std::string& configPath) {
  parseOptionalConfig(dir, configPath);
  std::vector<std::string> lines;
  std::unordered_set<std::string> keepF32;
  for (const auto& [rec, shape] : Model::bundleShapes(dir)) {
    const size_t slash = rec.rfind('/');
    if (slash == std::string::npos || !rec.compare(0, 9, "__meta__/")) continue;
    const std::string name = "w/" + rec.substr(0, slash) + "." + rec.substr(slash + 1);
    if ((name.rfind("w/autoencoder.decoder.", 0) == 0 || name.rfind("w/autoencoder.encoder.", 0) == 0) &&
        isAePairIndicator(name))
      die("rfd4p: autoencoder pair-track checkpoints are not supported on Metal (found %s)", name.c_str());
    if (shape.size() <= 1) keepF32.insert(name);
    long long n = 1;
    for (long long d : shape) n *= d;
    lines.push_back("b " + name + " " + rec + " 0 " + std::to_string(n));
    lines.push_back("m " + name + "#r " + std::to_string(shape.size()));
    for (size_t k = 0; k < shape.size(); ++k) lines.push_back("m " + name + "#" + std::to_string(k) + " " + std::to_string(shape[k]));
  }
  auto halfFilter = [&keepF32](const std::string& name, size_t n) {
    if (keepF32.count(name)) return false;
    return shouldLoadHalf(name, n);
  };
  M.loadBundleWalk(dir, lines, HALF ? std::function<bool(const std::string&, size_t)>(halfFilter)
                                    : std::function<bool(const std::string&, size_t)>(nullptr));
}

void checkDims() {
  auto dim = [](const std::string& name, int k) { return (int)M.dim("w/" + name, k); };
  D_.D = dim("nn.init_repr_factory.linear_out.weight", 0);
  D_.seqDim = dim("nn.init_repr_factory.linear_out.weight", 1);
  D_.C = dim("nn.cond_factory.linear_out.weight", 0);
  D_.condDim = dim("nn.cond_factory.linear_out.weight", 1);
  const bool hasPairTrack = M.has("w/nn.pair_repr_builder.init_repr_factory.linear_out.weight");
  D_.P = hasPairTrack ? dim("nn.pair_repr_builder.init_repr_factory.linear_out.weight", 0) : 0;
  D_.pairDim = hasPairTrack ? dim("nn.pair_repr_builder.init_repr_factory.linear_out.weight", 1) : 0;
  D_.hasPairCond = hasPairTrack && M.has("w/nn.pair_repr_builder.cond_factory.linear_out.weight");
  D_.pairCondDim = D_.hasPairCond ? dim("nn.pair_repr_builder.cond_factory.linear_out.weight", 1) : 0;
  D_.H = M.has("w/nn.transformer_layers.0.mhba.mha.to_bias.weight")
             ? dim("nn.transformer_layers.0.mhba.mha.to_bias.weight", 0)
             : D_.cfgHeads;
  if (D_.cfgHeads > 0 && D_.H > 0 && D_.H != D_.cfgHeads)
    die("rfd4p: trunk head count mismatch (weights=%d, config.json=%d)", D_.H, D_.cfgHeads);
  D_.latent = dim("nn.local_latents_linear.1.weight", 0);
  const bool hasSeq0 = M.has("w/nn.sequence_readout.0.weight");
  const bool hasSeq1 = M.has("w/nn.sequence_readout.1.weight");
  if (hasSeq0 != hasSeq1 || (!hasSeq1 && (M.has("w/nn.sequence_readout.0.bias") || M.has("w/nn.sequence_readout.1.bias"))))
    die("rfd4p: incomplete sequence_readout head weights (0.weight=%d, 1.weight=%d)", (int)hasSeq0, (int)hasSeq1);
  D_.hasSeqReadout = hasSeq1;
  D_.types = D_.hasSeqReadout ? dim("nn.sequence_readout.1.weight", 0) : 0;
  if (D_.hasSeqReadout && D_.types <= 0)
    die("rfd4p: invalid sequence_readout output width %d", D_.types);
  const bool hasInsQ = M.has("w/nn.insertion_q_proj.weight");
  const bool hasInsK = M.has("w/nn.insertion_k_proj.weight");
  if (hasInsQ != hasInsK || (!hasInsQ && (M.has("w/nn.insertion_q_proj.bias") || M.has("w/nn.insertion_k_proj.bias"))))
    die("rfd4p: incomplete insertion head weights (q_proj=%d, k_proj=%d)", (int)hasInsQ, (int)hasInsK);
  D_.hasInsertion = hasInsQ && hasInsK;
  int layers = 0;
  while (M.has("w/nn.transformer_layers." + std::to_string(layers) + ".mhba.mha.to_qkv.weight")) layers += 1;
  D_.layers = layers;
  D_.hasPairUpdate.assign((size_t)std::max(layers, 0), 0);
  D_.T = 0;
  D_.hasTriMult = false;
  for (int l = 0; l < layers; ++l) {
    const std::string q = "nn.pair_update_layers." + std::to_string(l) + ".";
    if (M.has("w/" + q + "linear_x.weight")) {
      D_.hasPairUpdate[(size_t)l] = 1;
      if (M.has("w/" + q + "tri_mult_out.linear_a_p.weight")) {
        D_.hasTriMult = true;
        if (D_.T == 0) D_.T = dim(q + "tri_mult_out.linear_a_p.weight", 0);
      }
    }
  }
  D_.hasRecycle = M.has("w/nn.s_cycle_norm.weight") && M.has("w/nn.s_cycle_proj.weight");
  D_.useQkln = M.has("w/nn.transformer_layers.0.mhba.mha.q_layer_norm.weight") &&
               M.has("w/nn.transformer_layers.0.mhba.mha.k_layer_norm.weight");
  const int trans2 = dim("nn.transformer_layers.0.transition.transition.swish_linear.0.weight", 0);
  const int cond2 = dim("nn.transition_c_1.swish_linear.0.weight", 0);
  if (D_.D <= 0 || D_.H <= 0 || D_.D % D_.H != 0 || D_.C <= 0 || D_.P < 0 || D_.layers <= 0 || D_.latent <= 0 ||
      (D_.hasSeqReadout && D_.types <= 0) || trans2 <= 0 || trans2 % 2 != 0 || cond2 <= 0 || cond2 % 2 != 0)
    die("rfd4p: invalid trunk tensor dimensions D=%d P=%d C=%d H=%d layers=%d latent=%d types=%d",
        D_.D, D_.P, D_.C, D_.H, D_.layers, D_.latent, D_.types);
  D_.transInner = trans2 / 2;
  D_.condInner = cond2 / 2;
  D_.transExp = D_.transInner / D_.D;
  D_.condExp = D_.condInner / D_.C;
  if (!CONFIG_HAS_NORM_TYPE)
    D_.ln = M.has("w/nn.transformer_layers.0.mhba.mha.node_norm.bias");
  for (uint8_t u : D_.hasPairUpdate)
    if (u && D_.hasTriMult && D_.T <= 0) die("rfd4p: pair update layer present with invalid tri_mult_c=%d", D_.T);
}
