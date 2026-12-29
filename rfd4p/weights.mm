// af3-any-model's rfd4p/rfd4p.<storage>.bin.zst read as this port's weights - and the widths checked against it.
//
// 🔴 A WALK OF NOTHING BUT RENAMES. The blob is NVIDIA's state dict as records (converters/rfd4p.py: `a.b.weight` as
// scope `a.b`, name `weight`), so every tensor arrives under the checkpoint's own PyTorch name, `w/a.b.weight`, and
// `cpu/rfd4p/reference.js` can still be read as the spec directly. int8 by default (cpp/featurise/fetch.h), decoded on
// the device like every other model's blob.
#include "rfd4p.h"
#include <unistd.h>

Dims D_;
// 🔴 HALF BY DEFAULT, AND THE MEASUREMENT IS WHY. Over 54 tokens every trunk stage is within 1e-4 of the CPU
// reference on the reference's own input and the chained trunk within 1.6e-4, the designs come out with the same
// geometry (CA-CA median 3.81 A), and a generation is 3.5x faster: 12.58 s -> 3.63 s for a 60-step design, and
// 3.36 -> 1.00 s for a 183-token one. `--f32` is the exact arm and the one the oracle gate's tight bounds
// belong to; it is one flag away and the recipe in main.mm runs both.
bool HALF = true;
bool NO_INSERTION = false;

void loadWeights(const std::string& dir) {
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
  // 🔴 EVERY TENSOR FLOAT32 UNTIL A STAGE ASKS OTHERWISE. The trunk's GEMMs are held to a float64 CPU reference at
  // 1e-7 to start with, and a half weight is a 1e-3 arm: it goes in per stage, measured, not as a global default.
  M.loadBundleWalk(dir, lines, HALF ? [](const std::string& name, size_t n) {
    return n >= 4096 && name.find("_norm") == std::string::npos && name.find("ln_out") == std::string::npos;
  } : std::function<bool(const std::string&, size_t)>(nullptr));
}

void checkDims() {
  auto dim = [](const char* name, int k) { return (int)M.dim(std::string("w/") + name, k); };
  const Dims want = D_;
  D_.D = dim("nn.init_repr_factory.linear_out.weight", 0);
  D_.seqDim = dim("nn.init_repr_factory.linear_out.weight", 1);
  D_.C = dim("nn.cond_factory.linear_out.weight", 0);
  D_.condDim = dim("nn.cond_factory.linear_out.weight", 1);
  D_.P = dim("nn.pair_repr_builder.init_repr_factory.linear_out.weight", 0);
  D_.pairDim = dim("nn.pair_repr_builder.init_repr_factory.linear_out.weight", 1);
  D_.pairCondDim = dim("nn.pair_repr_builder.cond_factory.linear_out.weight", 1);
  D_.H = dim("nn.transformer_layers.0.mhba.mha.to_bias.weight", 0);
  D_.T = dim("nn.pair_update_layers.0.tri_mult_out.linear_a_p.weight", 0);
  int layers = 0;
  while (M.has("w/nn.transformer_layers." + std::to_string(layers) + ".mhba.mha.to_bias.weight")) layers += 1;
  D_.layers = layers;
  // 🔴 REFUSED BY NAME RATHER THAN FOLDED: a checkpoint of other widths is a different network, and the kernels
  // here are built for these. webgpu/rfd4p/trunk.js's `checkConfig` says the same thing from the config's side.
  if (D_.D != want.D || D_.P != want.P || D_.C != want.C || D_.H != want.H || D_.T != want.T || D_.layers != want.layers)
    die("rfd4p: these weights are D=%d P=%d C=%d H=%d T=%d over %d layers; these kernels are built for %d/%d/%d/%d/%d over %d",
        D_.D, D_.P, D_.C, D_.H, D_.T, D_.layers, want.D, want.P, want.C, want.H, want.T, want.layers);
  if (D_.seqDim < 35 || D_.condDim <= 0 || D_.pairDim <= 0 || D_.pairCondDim <= 0)
    die("rfd4p: invalid feature widths in weights (seqDim=%d condDim=%d pairDim=%d pairCondDim=%d)",
        D_.seqDim, D_.condDim, D_.pairDim, D_.pairCondDim);
}
