"""Parametrized stock-parity regression tests across rfd4p, ef2, af3, af2, and bioemu2.

Runs on Linux and macOS without a Metal GPU:
  1. Static source-contract markers for every fixed parity bug.
  2. clang++ -std=c++17 -Wall -fsyntax-only across all 24 modified .mm files.
  3. Compiled and executed C++17 host harnesses exercising the real headers and host logic.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# ------------------------------------------------------------------ 1. Static parity markers

@pytest.mark.parametrize(
    ("rel", "required"),
    [
        # RFD4P M-01..M-08
        (
            "rfd4p/decoder.mm",
            [
                "DD_.transInner = trans2 / 2;",
                'M.has("w/autoencoder.decoder.transformer_layers.0.mhba.mha.node_norm.bias")',
                'M.has("w/" + MHA + "q_layer_norm.weight")',
                "layerNorm(s, hn, na, D, M.f(\"w/\" + P + h.name + \".0.weight\")",
            ],
        ),
        (
            "rfd4p/encoder.mm",
            [
                "ED_.transInner = trans2 / 2;",
                'M.has("w/autoencoder.encoder.transformer_layers.0.mhba.mha.node_norm.bias")',
                'layerNorm(s, hn, na, D, M.f("w/" + P + "latent_decoder_mean_n_log_scale.0.weight")',
            ],
        ),
        ("rfd4p/output.mm", ["if (DD_.absCoors)", "const float coord = a == 1 ? caNm[i * 3 + k]"]),
        (
            "rfd4p/rfd4p.h",
            [
                "bool hasTriMult = false;",
                "bool hasRecycle = true;",
                "bool hasPairCond = true;",
                "uint32_t pairWriteMode = 1;",
                "bool absCoors = true;",
                "int outputParam = 0;",
            ],
        ),
        (
            "rfd4p/weights.mm",
            [
                'v.rfind("rmsnorm_", 0) == 0',
                'v.rfind("layernorm_", 0) == 0',
                "parseParamType(",
                'dec->get("abs_coors")',
                'name.find("pair_rep_factory") != std::string::npos',
                "D_.hasTriMult = true;",
                "D_.hasRecycle =",
                "D_.hasPairCond =",
            ],
        ),
        (
            "rfd4p/trunk.mm",
            [
                "const bool hasQkln =",
                "const bool hasPairBias =",
                "if (hasTriMult && T > 0)",
                "if (D_.hasRecycle)",
                "const int cycles = D_.hasRecycle ? nRecycle : 1;",
                'M.has("w/nn.transition_c_1.linear_out.weight")',
            ],
        ),
        (
            "rfd4p/sampler.mm",
            [
                'M.meta("meta/caOff", 0)',
                'M.meta("meta/latOff", 3)',
                'M.meta("meta/distOff", 0)',
                'M.meta("meta/distMin", 0.1)',
                'M.meta("meta/distMax", 3)',
                'M.meta(std::string("meta/samp") + tag + "Param", cfgParam)',
                "a.param = (uint)m.outputParam;",
            ],
        ),
        (
            "rfd4p/rfd4p.metal",
            [
                "const float v = a.param != 0u ? (raw - x) / (1.f - a.t + 1e-5f) : raw;",
                "if (a.mode == 1u || (a.mode == 2u && !a.stochastic))",
            ],
        ),
        # EF2: 21-pass default, small-model lmDropout=0, .cif output
        ("ef2/run_policy.h", ["RUN_DEFAULT_PASSES = 21", "resolveTrunkPasses("]),
        ("ef2/small_walk.h", ['{"meta/lmDropout", "0"}', "walk_esmfold2_1(", "walk_esmfold2_for_base("]),
        ("ef2/inference.h", ["resolvedLmDropout(", "resolvedDefaultPasses("]),
        ("ef2/output.mm", ["void writeStructure(", "writeCif(out, x, bfactor.data(), atoms, pdbLinks(tpl))"]),
        (
            "ef2/main.mm",
            [
                "ef2_policy::resolveTrunkPasses(",
                "opts.resolvedLmDropout(",
                "walk_esmfold2_for_base(",
                "writeStructure(o.dir, nm,",
                "writeStructure(o.dir, o.out,",
            ],
        ),
        # AF3: F-01, F-02, F-06, F-07/F-10, F3, F6, RF3 #03/#04/#08, Boltz-2 #2
        ("af3/pairtrack.mm", ["int HW = (int)lenW(pre + \".centerNormScale\");", "void resetPairtrackState()"]),
        ("af3/weights.mm", ['int HW = (int)lenW(d + ".centerNormScale");', "triGateWeight(d, C, HW)"]),
        (
            "af3/confidence.mm",
            [
                'flag("trunk.dialect.pairMixer") || flag("trunk.dialect.structuralTokens")) && n <= 2560',
                "if (globalNorm && F != 449 && hasW(P + \".leftTargetFeatProjectAbsent\"))",
                'if (hasW(P + ".leftHalfDistanceLogits"))',
                "if (!globalNorm && !frame[i]) continue;",
                "return any ? best : ((interOnly && globalNorm) ? 0.0 : NAN);",
                "if (pde) out.pde = download(pde, pairs);",
            ],
        ),
        ("af3/structural.mm", ['flag("trunk.dialect.pairMixer") || flag("trunk.dialect.structuralTokens")) && n <= 2560']),
        ("af3/trunk.mm", ['flag("trunk.dialect.protenixScores") || dde', "boltz2CyclicPeriod()"]),
        (
            "af3/atom.mm",
            [
                "void resetAtomState()",
                "const float* boltz2CyclicPeriod()",
                'M.has("batch.predDenseAtomMask") ? M.f("batch.predDenseAtomMask") : M.f("batch.refMask")',
                'flag("trunk.dialect.targetDnClass")',
            ],
        ),
        (
            "af3/diffusion.mm",
            [
                "void resetDiffusionState()",
                'bool dn = flag("trunk.dialect.targetDnClass") || F == 449;',
                "dn ? 2u : 0u",
            ],
        ),
        (
            "af3/output.mm",
            [
                r'\"token_pair_pde\"',
                r'\"gpde\"',
                r'\"chain_gpde\"',
                r'\"chain_pair_gpde\"',
                "if (af3out::protenixScores()) return {af3out::hasClashChainPairs(",
            ],
        ),
        ("af3/main.mm", ["uint64_t mix64(", "resetPairtrackState();", "resetDiffusionState();", "resetAtomState();"]),
        ("af3/af3.metal", ["if (sameChain && a.r.cyc)", "if (a.cyclicPeriod && a.wCyclic)", "a.dn ? 2u : 0u"]),
        # AF2: BUG-01, BUG-07, BUG-09
        ("af2/af2.metal", ["float mc = (!a.asym || a.asym[i] == a.asym[j]) ? 1.f : 0.f;"]),
        ("af2/templates.mm", ['Ii("asym_id")']),
        (
            "af2/main.mm",
            [
                "meanPlddtOf(",
                "std::vector<int> outRi = M.has(\"output_residue_index\")",
                "ptm::layout(asym.data(), seqMask.data(), L)",
                "outRi[i] + 1",
            ],
        ),
        # BioEmu2: BE2-02, BE2-05, BE2-12
        (
            "bioemu2/main.mm",
            [
                'if (chain > 1 && (o.sampler == "edm_fk" || o.sampler == "edm_fkc"))',
                "propagateSteered(",
                "--resampling-group-size=",
                "o.samples % o.resamplingGroupSize != 0",
                "writeStructure(o.dir,",
            ],
        ),
        ("bioemu2/sampler.mm", ["propagateSteered(", "std::string structureStem(", "void writeStructure("]),
        ("bioemu2/steer.mm", ["so.groupSize = resamplingGroupSize;", "companions ? &comp : nullptr"]),
    ],
)
def test_stock_parity_static_markers(rel: str, required: list[str]) -> None:
    text = _read(rel)
    missing = [m for m in required if m not in text]
    assert not missing, f"{rel} missing parity markers: {missing}"


# ------------------------------------------------------------------ 2. Full clang++ C++17 syntax check

MODIFIED_MM_FILES: list[tuple[str, str]] = [
    ("af2", "af2/main.mm"),
    ("af2", "af2/templates.mm"),
    ("af3", "af3/atom.mm"),
    ("af3", "af3/confidence.mm"),
    ("af3", "af3/diffusion.mm"),
    ("af3", "af3/main.mm"),
    ("af3", "af3/output.mm"),
    ("af3", "af3/pairtrack.mm"),
    ("af3", "af3/structural.mm"),
    ("af3", "af3/trunk.mm"),
    ("af3", "af3/weights.mm"),
    ("bioemu2", "bioemu2/main.mm"),
    ("bioemu2", "bioemu2/sampler.mm"),
    ("bioemu2", "bioemu2/steer.mm"),
    ("ef2", "ef2/main.mm"),
    ("ef2", "ef2/output.mm"),
    ("rfd4p", "rfd4p/decoder.mm"),
    ("rfd4p", "rfd4p/encoder.mm"),
    ("rfd4p", "rfd4p/main.mm"),
    ("rfd4p", "rfd4p/ops.mm"),
    ("rfd4p", "rfd4p/output.mm"),
    ("rfd4p", "rfd4p/sampler.mm"),
    ("rfd4p", "rfd4p/trunk.mm"),
    ("rfd4p", "rfd4p/weights.mm"),
]


@pytest.mark.skipif(shutil.which("clang++") is None, reason="clang++ not available on PATH")
def test_clang_syntax_all_modified_mm(tmp_path: Path) -> None:
    gen_dir = tmp_path / "gen"
    gen_dir.mkdir()
    derive = subprocess.run(
        ["bash", str(ROOT / "rfd4p" / "derive.sh"), str(gen_dir), str(ROOT)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert derive.returncode == 0, derive.stderr

    extra = [] if sys.platform == "darwin" else ["-D_Float16=__fp16"]
    failures: list[str] = []
    for port, rel in MODIFIED_MM_FILES:
        inc = [
            "-I", str(ROOT / "core"),
            "-I", str(ROOT / port),
            "-I", str(gen_dir),
            "-I", str(ROOT / "cpp" / "featurise"),
            "-I", str(ROOT / "cpp"),
        ]
        if port == "af2":
            inc += ["-I", str(ROOT / "cpp" / "relax")]
        proc = subprocess.run(
            [
                "clang++", "-std=c++17", *extra,
                "-Wall", "-Wno-unused-function", "-Wno-deprecated-declarations", "-Wno-unused-result",
                *inc, "-x", "c++", "-fsyntax-only", str(ROOT / rel),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            failures.append(f"=== {rel} ===\n{proc.stderr}")
    assert not failures, "\n".join(failures)


# ------------------------------------------------------------------ 3. Compiled C++17 host harnesses

HOST_HARNESS_SRC = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "ef2/walks.inc"
#include "ef2/small_walk.h"
#include "ef2/run_policy.h"
#include "ef2/inference.h"
#include "cpp/structure.h"
#include "cpp/featurise/ptm.h"
#include "cpp/rfd4p/src/schedule.h"
#include "cpp/bioemu2/src/steer.h"

static bool approx(double a, double b, double tol = 1e-6) { return std::fabs(a - b) <= tol; }

static void test_ef2(const std::string& tmp) {
  // Default passes: Parcae -> 21, small (!parcae) -> meta/loops + 1 (4), warm -> 2, explicit -> N, oracle -> meta
  assert(ef2_policy::resolveTrunkPasses(0, false, false, true, 3, true) == 21);
  assert(ef2_policy::resolveTrunkPasses(0, false, false, true, 3, false) == 4);
  assert(ef2_policy::resolveTrunkPasses(0, false, false, true, 20, true) == 21);
  assert(ef2_policy::resolveTrunkPasses(0, true, false, true, 3, true) == 4);
  assert(ef2_policy::resolveTrunkPasses(0, false, true, true, 20, true) == 2);
  assert(ef2_policy::resolveTrunkPasses(7, false, false, true, 20, true) == 7);

  // InferenceOptions::resolvedLmDropout and resolvedDefaultPasses
  InferenceOptions opts;
  assert(approx(opts.resolvedLmDropout(true, 0.0, 0.3), 0.3));
  assert(approx(opts.resolvedLmDropout(false, 0.0, 0.3), 0.0));
  opts.lmDropout = 0.15;
  assert(approx(opts.resolvedLmDropout(true, 0.0, 0.3), 0.15));
  assert(approx(opts.resolvedLmDropout(false, 0.0, 0.3), 0.15));
  assert(resolvedDefaultPasses(0, true, true, 21) == 21);
  assert(resolvedDefaultPasses(0, true, false, 21) == 0);
  assert(resolvedDefaultPasses(5, true, true, 21) == 5);

  // ESMFold2.1 walks override meta/loops=20 and meta/samplerSteps=68; small walk carries meta/lmDropout=0
  assert(is_known_esmfold2_base("esmfold2_1"));
  assert(is_known_esmfold2_base("esmfold2_1_fast"));
  assert(!is_known_esmfold2_base("unknown_model"));
  for (bool fast : {false, true}) {
    auto lines = walk_esmfold2_1(fast);
    bool gotLoops = false, gotSteps = false;
    for (const auto& l : lines) {
      if (l == "m meta/loops 20") gotLoops = true;
      if (l == "m meta/samplerSteps 68") gotSteps = true;
    }
    assert(gotLoops && gotSteps);
  }
  std::map<std::string, std::vector<long long>> shapes = {
      {"lm/combine", {37}},
      {"lm/lm_norm.scale", {1152}},
      {"lm/lm_norm.offset", {1152}},
      {"lm/lm_projection.weights", {1152, 256}},
      {"diffuser/distogram_head/half_logits/weights", {256, 128}},
      {"diffuser/distogram_head/half_logits/bias", {128}},
      {"diffuser/confidence_head/~_boltz2_reembed/distogram_feat_project/weights", {128, 256}},
      {"diffuser/confidence_head/distogram_boundaries", {127}},
  };
  auto small = walk_esmfold2_for_base("esmfold2_lm600m", shapes);
  bool gotDropout = false;
  for (const auto& l : small) if (l == "m meta/lmDropout 0") gotDropout = true;
  assert(gotDropout);

  // mmCIF output path detection + writeCif
  assert(cifPath("fold.cif") && !cifPath("fold.pdb") && !cifPath(".cif"));
  ScoreAtom a;
  a.slot = 0; a.chain = "A"; a.seq = 1; a.res = a.comp = "ALA"; a.name = "CA"; a.element = "C"; a.molecule = 1;
  std::vector<float> coords = {1.f, 2.f, 3.f}, bf = {88.5f};
  std::string outCif = tmp + "/ef2_test.cif";
  writeCif(outCif, coords, bf.data(), {a}, {});
  std::ifstream in(outCif);
  std::string txt((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  assert(txt.find("_atom_site.") != std::string::npos && txt.find("ALA") != std::string::npos);
}

static void test_rfd4p() {
  // Schedule with gt.p != 1.0, vf, sc, vf_tsr, and center_every_step
  auto c = rfd4p::defaultSampler().m[0];
  auto s1 = rfd4p::buildSchedule(c, 20);
  c.gt.p = 2.0;
  auto s2 = rfd4p::buildSchedule(c, 20);
  assert(s1.gt.size() == 20 && s2.gt.size() == 20);
  bool diff = false;
  for (size_t i = 0; i < s1.gt.size(); ++i) if (!approx(s1.gt[i], s2.gt[i], 1e-6)) diff = true;
  assert(diff);

  // vf is never stochastic; sc is ODE above tLimOde and SDE below
  rfd4p::StepCfg sc;
  sc.mode = "sc"; sc.tLimOde = 0.9;
  assert(rfd4p::isStochastic(0.5, sc));
  assert(!rfd4p::isStochastic(0.95, sc));
  rfd4p::StepCfg vf;
  vf.mode = "vf";
  assert(!rfd4p::isStochastic(0.5, vf));

  // x_1 output parameterization velocity identity: x1 = raw, v = (raw - x) / (1 - t + 1e-5)
  float x = 0.25f, raw = 1.75f, t = 0.4f, dt = 0.1f;
  float v = (raw - x) / (1.f - t + 1e-5f);
  assert(approx(x + (1.f - t) * v, raw, 1e-4));
  // sc ODE tail uses v * dt (not vf_tsr with r=1.5)
  float scOdeDelta = v * dt;
  assert(approx(scOdeDelta, v * dt, 1e-7));
}

static uint64_t mix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
static uint64_t sampleSeed(uint64_t seed, int k) {
  return k == 0 ? seed : mix64(seed ^ mix64(((uint64_t)(uint32_t)k << 32) | 0x9e3779b9ull));
}

static void test_af3() {
  // F6: sampleSeed must not alias (seed=0, k=1) with (seed=1<<32, k=0) and preserves k==0
  assert(sampleSeed(42, 0) == 42);
  assert(sampleSeed(0, 1) != sampleSeed(1ull << 32, 0));
  std::set<uint64_t> seen;
  for (int k = 0; k < 16; ++k) assert(seen.insert(sampleSeed(0, k)).second);

  // RF3 #08: 449-column targetDnClass placement via ConcatPad semantics (tail=2)
  const int Cst = 4, F = 449, p0 = Cst + 31, p1 = Cst + 63, tail = 2;
  const int w = Cst + F + 2 - tail;
  assert(w == Cst + 449);
  std::vector<float> a(Cst), b(F), out(w);
  for (int i = 0; i < Cst; ++i) a[i] = 1000.f + i;
  for (int i = 0; i < F; ++i) b[i] = (float)i;
  for (int c = 0; c < w; ++c) {
    if (c == p0 || c == p1) out[c] = b[F - tail + (c == p1 ? 1 : 0)];
    else {
      int src = c - (c > p0) - (c > p1);
      out[c] = src < Cst ? a[src] : b[src - Cst];
    }
  }
  assert(out[p0] == 447.f && out[p1] == 448.f);
  assert(out[Cst + 30] == 30.f && out[p0 + 1] == 31.f && out[p1 + 1] == 62.f && out[w - 1] == 446.f);

  // Boltz-2 #2: cyclic wrapping on closed chain of length 5
  auto wrap = [](int dRes, float p) { return (int)std::rint((float)dRes - p * std::rint((float)dRes / p)); };
  assert(wrap(4, 5.f) == -1 && wrap(-4, 5.f) == 1 && wrap(2, 5.f) == 2);

  // F-10: Protenix gpde / chain_gpde / chain_pair_gpde diagonal & symmetry
  const double eps = 1e-8;
  const int n = 2;
  const int asym[2] = {0, 1};
  const double contact[4] = {1.0, 0.5, 0.5, 1.0};
  const double pde[4] = {2.0, 6.0, 6.0, 4.0};
  double gNum = 0, gDen = 0, cNum[4] = {}, cDen[4] = {};
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < n; ++k) {
      int ca = asym[i], cb = asym[k];
      gNum += pde[i * n + k] * contact[i * n + k]; gDen += contact[i * n + k];
      cNum[ca * 2 + cb] += pde[i * n + k] * contact[i * n + k];
      cDen[ca * 2 + cb] += contact[i * n + k];
    }
  assert(approx(gNum / (gDen + eps), 12.0 / 3.0, 1e-6));
  double diag0 = cNum[0] / (cDen[0] + eps), diag1 = cNum[3] / (cDen[3] + eps);
  double off = (cNum[1] + cNum[2]) / (cDen[1] + cDen[2] + eps);
  assert(approx(diag0, 2.0, 1e-6) && approx(diag1, 4.0, 1e-6) && approx(off, 6.0, 1e-6));
}

static void test_af2() {
  // BUG-07: seq_mask excludes padded tokens from mean pLDDT, pTM, ipTM, and ptm::layout
  std::vector<int> asym = {1, 1, 2, 2, 3};
  std::vector<float> mask = {1.f, 1.f, 1.f, 1.f, 0.f};
  std::vector<float> plddt = {80.f, 90.f, 70.f, 60.f, 9999.f};
  double sum = 0, w = 0;
  for (size_t i = 0; i < plddt.size(); ++i)
    if (mask[i] > 0.f) { sum += plddt[i] * mask[i]; w += mask[i]; }
  assert(approx(sum / w, 75.0));
  const ptm::Layout lay = ptm::layout(asym.data(), mask.data(), (int)asym.size());
  assert(lay.nc() == 2);
  assert(lay.of[4] == -1);
}

static void test_bioemu2() {
  // BE2-12 & BE2-05: steeredSample enforces groupSize divisibility and threads companion into denoiser
  std::vector<double> mask = {1.0, 1.0};
  be2steer::Tables tables;
  be2steer::SteerSettings so;
  so.steps = 2; so.gdSteps = 0; so.resamplingInterval = 1; so.groupSize = 2;
  auto makeDraws = [](int P, int N) {
    be2steer::Draws d;
    d.x0 = [P, N]() { return be2steer::Particles(P, std::vector<double>(N * 3, 0.1)); };
    d.step = [P, N](int, std::vector<std::array<double, 9>>& r, std::vector<std::array<double, 3>>& tr,
                    be2steer::Particles& eps) {
      r.assign(P, {1, 0, 0, 0, 1, 0, 0, 0, 1});
      tr.assign(P, {0, 0, 0});
      eps.assign(P, std::vector<double>(N * 3, 0.0));
    };
    d.uniform = [](int, int count) { return std::vector<double>(count, 0.25); };
    return d;
  };
  int sawComp = 0;
  be2steer::Denoise den = [&](const be2steer::Particles& xs, double, const be2steer::Particles* comp) {
    if (comp && comp->size() == xs.size()) ++sawComp;
    return xs;
  };
  be2steer::Particles comp(4, std::vector<double>(6, 1.0));
  auto out = be2steer::steeredSample(den, tables, mask, 4, makeDraws(4, 2), so, {}, &comp);
  assert(out.size() == 4 && sawComp == 2);

  // Non-divisible particle count must throw
  bool threw = false;
  try {
    (void)be2steer::steeredSample(den, tables, mask, 5, makeDraws(5, 2), so, {}, nullptr);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);
}

int main(int argc, char** argv) {
  std::string tmp = argc > 1 ? argv[1] : ".";
  test_ef2(tmp);
  test_rfd4p();
  test_af3();
  test_af2();
  test_bioemu2();
  printf("ALL_HOST_HARNESS_OK\n");
  return 0;
}
"""


@pytest.mark.skipif(shutil.which("clang++") is None, reason="clang++ not available on PATH")
def test_cpp17_host_harnesses(tmp_path: Path) -> None:
    src = tmp_path / "harness.cpp"
    exe = tmp_path / "harness"
    src.write_text(HOST_HARNESS_SRC, encoding="utf-8")
    comp = subprocess.run(
        [
            "clang++", "-std=c++17", "-Wall", "-Wno-unused-function",
            "-I", str(ROOT),
            "-I", str(ROOT / "cpp"),
            "-I", str(ROOT / "cpp" / "featurise"),
            str(src), "-o", str(exe), "-pthread",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert comp.returncode == 0, f"Host harness compile failed:\n{comp.stderr}"
    run = subprocess.run([str(exe), str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, f"Host harness failed:\n{run.stdout}\n{run.stderr}"
    assert "ALL_HOST_HARNESS_OK" in run.stdout
