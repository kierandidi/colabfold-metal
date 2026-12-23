// af3-any-model's rfd4p/rfd4p.<storage>.bin.zst read as this port's weights - and the widths checked against it.
//
// 🔴 A WALK OF NOTHING BUT RENAMES. The blob is NVIDIA's state dict as records (converters/rfd4p.py: `a.b.weight` as
// scope `a.b`, name `weight`), so every tensor arrives under the checkpoint's own PyTorch name, `w/a.b.weight`, and
// `cpu/rfd4p/reference.js` can still be read as the spec directly. int8 by default (cpp/featurise/fetch.h), decoded on
// the device like every other model's blob.
#include "rfd4p.h"
#include "json.h"
#include <fstream>
#include <sstream>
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
std::string WEIGHTS_DIR_;
bool CONFIG_HAS_NORM_TYPE = false;

void parseOptionalConfig(const std::string& dir) {
  CONFIG_HAS_NORM_TYPE = false;
  D_.ln = false;
  D_.triGate = 0;
  D_.pairWriteMode = 0;
  std::ifstream in(dir + "/config.json");
  if (!in) return;
  std::ostringstream ss;
  ss << in.rdbuf();
  try {
    const lf::Json cfg = lf::parseJson(ss.str());
    const lf::Json* nn = cfg.get("nn");
    if (!nn || !nn->isObject()) nn = cfg.get("model");
    if (!nn || !nn->isObject()) nn = &cfg;
    if (const lf::Json* nt = nn->get("norm_type"); nt && nt->isString()) {
      CONFIG_HAS_NORM_TYPE = true;
      D_.ln = nt->s.find("layer") != std::string::npos;
    }
    if (const lf::Json* tg = nn->get("tri_mult_gate"); tg && tg->isString())
      D_.triGate = (tg->s == "silu" || tg->s == "swish") ? 1u : 0u;
    if (const lf::Json* pw = nn->get("pair_write"); pw && pw->isString())
      D_.pairWriteMode = (pw->s == "outer_sum" || pw->s == "sum" || pw->s == "add") ? 1u : 0u;
  } catch (...) {
  }
}

bool shouldLoadHalf(const std::string& name, size_t n) {
  (void)n;
  if (name.size() < 7 || name.compare(name.size() - 7, 7, ".weight") != 0) return false;
  if (name.find("_norm") != std::string::npos || name.find("layer_norm") != std::string::npos ||
      name.find("ln_out") != std::string::npos || name.find("embedding") != std::string::npos ||
      name.find("ca_linear") != std::string::npos)
    return false;
  return true;
}
}  // namespace

void loadWeights(const std::string& dir) {
  WEIGHTS_DIR_ = dir;
  parseOptionalConfig(dir);
  std::vector<std::string> lines;
  for (const auto& [rec, shape] : Model::bundleShapes(dir)) {
    const size_t slash = rec.rfind('/');
    if (slash == std::string::npos || !rec.compare(0, 9, "__meta__/")) continue;
    const std::string name = "w/" + rec.substr(0, slash) + "." + rec.substr(slash + 1);
    long long n = 1;
    for (long long d : shape) n *= d;
    lines.push_back("b " + name + " " + rec + " 0 " + std::to_string(n));
    lines.push_back("m " + name + "#r " + std::to_string(shape.size()));
    for (size_t k = 0; k < shape.size(); ++k) lines.push_back("m " + name + "#" + std::to_string(k) + " " + std::to_string(shape[k]));
  }
  M.loadBundleWalk(dir, lines, HALF ? std::function<bool(const std::string&, size_t)>(shouldLoadHalf)
                                    : std::function<bool(const std::string&, size_t)>(nullptr));
}

void checkDims() {
  auto dim = [](const std::string& name, int k) { return (int)M.dim("w/" + name, k); };
  D_.D = dim("nn.init_repr_factory.linear_out.weight", 0);
  D_.seqDim = dim("nn.init_repr_factory.linear_out.weight", 1);
  D_.C = dim("nn.cond_factory.linear_out.weight", 0);
  D_.condDim = dim("nn.cond_factory.linear_out.weight", 1);
  D_.P = dim("nn.pair_repr_builder.init_repr_factory.linear_out.weight", 0);
  D_.pairDim = dim("nn.pair_repr_builder.init_repr_factory.linear_out.weight", 1);
  D_.pairCondDim = dim("nn.pair_repr_builder.cond_factory.linear_out.weight", 1);
  D_.H = dim("nn.transformer_layers.0.mhba.mha.to_bias.weight", 0);
  D_.latent = dim("nn.local_latents_linear.1.weight", 0);
  D_.types = dim("nn.sequence_readout.1.weight", 0);
  int layers = 0;
  while (M.has("w/nn.transformer_layers." + std::to_string(layers) + ".mhba.mha.to_qkv.weight")) layers += 1;
  D_.layers = layers;
  D_.hasPairUpdate.assign((size_t)std::max(layers, 0), 0);
  D_.T = 0;
  for (int l = 0; l < layers; ++l) {
    const std::string q = "nn.pair_update_layers." + std::to_string(l) + ".";
    if (M.has("w/" + q + "linear_x.weight")) {
      D_.hasPairUpdate[(size_t)l] = 1;
      if (D_.T == 0 && M.has("w/" + q + "tri_mult_out.linear_a_p.weight"))
        D_.T = dim(q + "tri_mult_out.linear_a_p.weight", 0);
    }
  }
  const int trans2 = dim("nn.transformer_layers.0.transition.transition.swish_linear.0.weight", 0);
  const int cond2 = dim("nn.transition_c_1.swish_linear.0.weight", 0);
  if (D_.D <= 0 || D_.H <= 0 || D_.D % D_.H != 0 || D_.C <= 0 || D_.P <= 0 || D_.layers <= 0 || D_.latent <= 0 ||
      D_.types <= 0 || trans2 <= 0 || trans2 % (2 * D_.D) != 0 || cond2 <= 0 || cond2 % (2 * D_.C) != 0)
    die("rfd4p: invalid trunk tensor dimensions D=%d P=%d C=%d H=%d layers=%d latent=%d types=%d",
        D_.D, D_.P, D_.C, D_.H, D_.layers, D_.latent, D_.types);
  D_.transExp = trans2 / (2 * D_.D);
  D_.condExp = cond2 / (2 * D_.C);
  if (!CONFIG_HAS_NORM_TYPE)
    D_.ln = M.has("w/nn.transformer_layers.0.mhba.mha.node_norm.bias");
  for (uint8_t u : D_.hasPairUpdate)
    if (u && D_.T <= 0) die("rfd4p: pair update layer present with invalid tri_mult_c=%d", D_.T);
}
