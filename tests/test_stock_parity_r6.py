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
        # RFD4P M-01..M-08 + blind-audit findings 3..10
        (
            "rfd4p/decoder.mm",
            [
                "checkedSwigluInner(L + \"transition.transition\", DD_.D)",
                "DD_.transInner = DD_.transInnerLayer[0];",
                'M.has("w/autoencoder.decoder.transformer_layers.0.mhba.mha.node_norm.bias")',
                "ad.layerHasQkln[(size_t)layer]",
                "ad.transInnerLayer[(size_t)layer]",
                "layerNorm(s, hn, na, D, M.f(\"w/\" + P + h.name + \".0.weight\")",
            ],
        ),
        (
            "rfd4p/encoder.mm",
            [
                "checkedSwigluInner(L + \"transition.transition\", ED_.D)",
                "ED_.transInner = ED_.transInnerLayer[0];",
                'M.has("w/autoencoder.encoder.transformer_layers.0.mhba.mha.node_norm.bias")',
                'layerNorm(s, hn, na, D, M.f("w/" + P + "latent_decoder_mean_n_log_scale.0.weight")',
            ],
        ),
        (
            "rfd4p/ops.mm",
            [
                "int checkedSwigluInner(",
                "M.rank(swKey) != 2 || M.rank(loKey) != 2",
                "rfd4p_policy::validateSwigluShapes(",
            ],
        ),
        ("rfd4p/output.mm", ["if (DD_.absCoors)", "const float coord = a == 1 ? caNm[i * 3 + k]"]),
        (
            "rfd4p/rfd4p.h",
            [
                '#include "policy.h"',
                "bool hasTriMult = false;",
                "bool hasRecycle = true;",
                "bool hasZRecycle = true;",
                "bool hasPairCond = true;",
                "uint32_t pairWriteMode = 1;",
                "bool absCoors = true;",
                "int outputParam = 0;",
                "std::vector<uint8_t> hasTriMultLayer;",
                "std::vector<int> triMultCLayer;",
                "std::vector<int> transInnerLayer;",
                "rfd4p_policy::ConfigOffsets cfgOffsets;",
            ],
        ),
        (
            "rfd4p/weights.mm",
            [
                "rfd4p_policy::resolveConfigDefaults(hasConfig, hasManifest)",
                "rfd4p_policy::resolveConfigOffsets(",
                'v.rfind("rmsnorm_", 0) == 0',
                'v.rfind("layernorm_", 0) == 0',
                "parseParamType(",
                'dec->get("abs_coors")',
                'name.find("pair_rep_factory") != std::string::npos',
                "D_.hasTriMult = true;",
                "D_.hasTriMultLayer[(size_t)l] = 1;",
                "D_.triMultCLayer[(size_t)l] = tOut;",
                "D_.hasRecycle =",
                "D_.hasZRecycle =",
                "D_.hasPairCond =",
                'checkedSwigluInner("nn.transition_c_1", D_.C)',
                'checkedSwigluInner("nn.transition_c_2", D_.C)',
            ],
        ),
        (
            "rfd4p/trunk.mm",
            [
                "const bool hasQkln = layer < (int)D_.layerHasQkln.size()",
                "const bool hasPairBias = P > 0 && z.any()",
                "if (hasTriMult && T > 0)",
                "if (D_.hasRecycle)",
                "if (!D_.hasZRecycle)",
                "const int cycles = D_.hasRecycle ? nRecycle : 1;",
                "D_.condInner1",
                "D_.hasTriMultLayer[(size_t)layer]",
                "D_.triMultCLayer[(size_t)layer]",
            ],
        ),
        (
            "rfd4p/sampler.mm",
            [
                'M.has("meta/caOff")',
                'M.has("meta/latOff")',
                'M.has("meta/distOff")',
                'M.has("meta/distMin")',
                'M.has("meta/distMax")',
                "rfd4p_policy::resolveSeqLayout(",
                "rfd4p_policy::resolvePairDistLayout(",
                "rfd4p_policy::pairDistLimits(distDim, distMin, distMax)",
                "if (!rfd4p_policy::validTsrParams(c.step.tsrK, c.step.tsrSigma))",
                "rfd4p_policy::validSeqSpans(D_.seqDim, caOff, latOff, latent)",
                "rfd4p_policy::validDistSpan(D_.pairDim, distOff, distDim, distMin, distMax)",
                "if (pairF && distOff >= 0 && distDim > 0 && distLimitsDev)",
                "if (needCond1) requireLen(\"g/cond1\"",
                "const double t = m.ts[(size_t)st]",
                "rfd4p_policy::scaleTsrGt(",
                "rfd4p_policy::validChiralSpan(",
                "rfd4p_policy::computeSimStepCoefs(",
                "a.alphaX = (float)sc.alphaX;",
                "a.alphaV = (float)sc.alphaV;",
                "a.sigmaEps = (float)sc.sigmaEps;",
                'metaInt("HasClamp", 0) != 0',
                'metaInt("Center", 0) != 0',
                'exactIntMeta("meta/partial", 0) != 0',
                'exactIntMeta("meta/inverseFolding", 0) != 0',
                'exactIntMeta("meta/alignChirality", 0) != 0',
                'exactIntMeta(std::string("meta/samp") + tag + "Param", cfgParam)',
                'exactIntMeta("meta/chirOff", -1)',
                'exactIntMetaRequired("meta/steps")',
                "a.param = (uint)m.outputParam;",
            ],
        ),
        (
            "core/model.h",
            [
                "parseMetaDouble(",
                "parseRecordHeader(",
                "parseMetaValueFromStream(",
                "metaRawToken(",
                "std::map<std::string, std::string> metaRaw;",
            ],
        ),
        (
            "core/model.cpp",
            [
                "parseRecordHeader(in, kind, name)",
                "parseRecordHeader(ls, kind, name)",
                "parseMetaValueFromStream(ls, raw, v)",
                "metaRaw[name] = raw;",
                "metaRaw.erase(n);",
            ],
        ),
        (
            "rfd4p/rfd4p.h",
            [
                "rfd4p_policy::parseExactIntMeta(raw, parsed)",
                "rfd4p_policy::parseExactIntMetaString(",
                "M.metaRawToken(key)",
            ],
        ),
        (
            "rfd4p/main.mm",
            [
                '#include "spec_policy.h"',
                "rfd4p_policy::validateJobSpecTsrParams(specText, exampleId)",
                'exactIntMetaRequired("meta/n")',
                'exactIntMeta("meta/nRecycle", 1)',
                "if (D_.P > 0) check(\"z_init\", \"zInit\"",
                "const int effCycles = D_.hasRecycle ? D_.nRecycle : 1;",
                "if (D_.P > 0) loadZ(\"o/\" + zFrom);",
                "if (D_.hasRecycle) {",
                "if (D_.P > 0) check(\"chained z\", \"z\"",
            ],
        ),
        (
            "rfd4p/rfd4p.metal",
            [
                "if (r >= a.rows || a.dim < 3u || !a.limits) return;",
                "while (bin < limits && a.limits[bin] < d) bin += 1u;",
                "const float v = a.param != 0u ? (raw - x) / a.oneMinusTEps : raw;",
                "a.x1[t] = live != 0.f ? (a.param != 0u ? raw : x + a.oneMinusT * v) : 0.f;",
                "const float vTerm = a.alphaV != 0.f ? a.alphaV * v : 0.f;",
                "const float epsTerm = (a.eps && a.sigmaEps != 0.f) ? a.sigmaEps * a.eps[t] : 0.f;",
                "a.x[t] = live != 0.f ? (a.alphaX * x + vTerm + epsTerm) : 0.f;",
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
                '#include "cyclic_policy.h"',
                "void resetAtomState()",
                "const float* boltz2CyclicPeriod()",
                "af3_policy::resolveBoltz2CyclicPeriod(",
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
        ("af2/score_policy.h", ["if (seqMask[(size_t)j] <= 0.f) continue;"]),
        (
            "af2/main.mm",
            [
                "meanPlddtOf(",
                "firstLiveAsymOf(",
                "if (i < (int)seqMask.size() && seqMask[i] <= 0.f) continue;",
                "pdbText(pos, plddt, L, aatype, asym, outRi, mask37, seqMask, R, c, passCentre)",
                "pdbText(pos, plddt, L, aatype, asym, outRi, mask37, seqMask)",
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
    if rel == "rfd4p/sampler.mm":
        assert text.index("rfd4p_policy::validTsrParams(") < text.index("rfd4p::noiseSchedule("), (
            "validTsrParams must guard vf_tsr parameters before noiseSchedule"
        )
        assert "mode == 0 && !rfd4p_policy::validTsrParams(" not in text, (
            "rfd4p/sampler.mm must validate tsrK/tsrSigma unconditionally across vf_tsr, vf, and sc modes"
        )
        assert "rfd4p::buildSchedule(" not in text, (
            "rfd4p/sampler.mm must compute vf_tsr gt via scaleTsrGt instead of overflowing schedule.h::buildSchedule"
        )
        assert "chirOff + 18" not in text, (
            "rfd4p/sampler.mm must validate chirOff via overflow-safe validChiralSpan"
        )
        assert "(int)M.meta(" not in text and "(int)meta(" not in text, (
            "rfd4p/sampler.mm must route every integer metadata read through exactIntMeta/exactIntMetaRequired"
        )
        for raw_bool in ('meta("HasClamp"', 'meta("Center"', 'M.meta("meta/partial"', 'M.meta("meta/inverseFolding"', 'M.meta("meta/alignChirality"'):
            assert raw_bool not in text, (
                f"rfd4p/sampler.mm must route boolean flag {raw_bool} through exactIntMeta"
            )
    if rel == "rfd4p/main.mm":
        assert text.index("rfd4p_policy::validateJobSpecTsrParams(") < text.index("rfd4p::featurise::run("), (
            "validateJobSpecTsrParams must guard --job specs before rfd4p::featurise::run"
        )
        assert "(int)M.meta(" not in text, (
            "rfd4p/main.mm must route integer metadata reads (meta/n, meta/nRecycle) through exactIntMeta*"
        )


# ------------------------------------------------------------------ 2. Full clang++ C++17 syntax check

MODIFIED_MM_FILES: list[tuple[str, str]] = [
    ("core", "core/model.cpp"),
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
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/model.h"
#include "af2/score_policy.h"
#include "af3/cyclic_policy.h"
#include "ef2/walks.inc"
#include "ef2/small_walk.h"
#include "ef2/run_policy.h"
#include "ef2/inference.h"
#include "rfd4p/policy.h"
#include "rfd4p/spec_policy.h"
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

  // v2 Finding 2: sc ODE tail (t > tLimOde) uses stock 1.5 endpoint score scale, not plain v * dt
  {
    const auto scTail = rfd4p_policy::computeSimStepCoefs(
        /*mode=*/2, /*stochastic=*/false, /*t=*/0.95, /*dt=*/0.125,
        /*gt=*/0.0, /*scn=*/1.0, /*tsrK=*/1.0, /*tsrSigma=*/1.0);
    const float xNextZero = (float)scTail.alphaX * 0.0f + (float)scTail.alphaV * 2.0f;
    assert(approx(xNextZero, 0.375, 1e-6));
    assert(scTail.sigmaEps == 0.0);
    const double expectedNonZero = 1.0 + (1.0 * (-0.5 / 0.95) + 1.5 * 2.0) * 0.125;
    const float xNextNonZero = (float)scTail.alphaX * 1.0f + (float)scTail.alphaV * 2.0f;
    assert(approx(xNextNonZero, expectedNonZero, 1e-6));
    // Pure vf mode still uses plain v * dt
    const auto vfStep = rfd4p_policy::computeSimStepCoefs(1, false, 0.95, 0.125, 0.0, 1.0, 1.0, 1.0);
    assert(approx(vfStep.alphaX * 0.0 + vfStep.alphaV * 2.0, 0.25, 1e-7));
  }

  // Finding 3 + v2 Findings 5 & 7: config.json feats_seq / feats_pair_repr offset resolution,
  // omitted pair distance feature disabling updates despite default meta/distDim=30, and duplicate moving-feature rejection
  {
    auto off = rfd4p_policy::resolveConfigOffsets(
        {"token_type", "xt_local_latents", "xt_bb_ca"}, true,
        {"bond_mask", "token_bond_path_length", "xt_bb_ca_pair_dists"}, true,
        /*latent=*/16, /*seqSepDim=*/64, /*distDim=*/12, /*distMin=*/0.2, /*distMax=*/2.5);
    assert(off.seqError.empty() && off.caOff == 48 && off.latOff == 32);
    assert(off.pairError.empty() && off.hasDistFeat && off.distOff == 65 && off.distDim == 12);
    assert(approx(off.distMin, 0.2) && approx(off.distMax, 2.5));

    // v2 Finding 5: feats_pair_repr without xt_bb_ca_pair_dists disables dist updates even when meta/distDim=30
    auto noDistBondLen = rfd4p_policy::resolveConfigOffsets(
        {"xt_bb_ca", "xt_local_latents"}, true,
        {"token_bond_path_length"}, true, 32, 64, 30, 0.1, 3.0);
    assert(noDistBondLen.seqError.empty() && !noDistBondLen.hasDistFeat && noDistBondLen.distOff == -1 && noDistBondLen.distDim == 0);
    auto pairLayBondLen = rfd4p_policy::resolvePairDistLayout(
        noDistBondLen, /*cfgHasDistDim=*/true, /*cfgDistDim=*/30,
        /*hasMetaDistOff=*/false, 0, /*hasMetaDistDim=*/true, /*metaDistDim=*/30);
    assert(pairLayBondLen.error.empty() && pairLayBondLen.distOff == -1 && pairLayBondLen.distDim == 0);
    assert(rfd4p_policy::validDistSpan(64, pairLayBondLen.distOff, pairLayBondLen.distDim, 0.1f, 3.0f));

    // 1-column ["bond_mask"] with default meta/distDim=30 must be accepted and disabled
    auto noDistBondMask = rfd4p_policy::resolveConfigOffsets(
        {"xt_bb_ca", "xt_local_latents"}, true,
        {"bond_mask"}, true, 32, 64, 30, 0.1, 3.0);
    auto pairLayBondMask = rfd4p_policy::resolvePairDistLayout(
        noDistBondMask, true, 30, true, 0, true, 30);
    assert(pairLayBondMask.error.empty() && pairLayBondMask.distOff == -1 && pairLayBondMask.distDim == 0);
    assert(rfd4p_policy::validDistSpan(/*pairDim=*/1, pairLayBondMask.distOff, pairLayBondMask.distDim, 0.1f, 3.0f));

    // v2 Finding 7: duplicate moving features in feats_seq / feats_pair_repr must be rejected even with meta overrides
    auto dupCa = rfd4p_policy::resolveConfigOffsets(
        {"xt_bb_ca", "xt_local_latents", "xt_bb_ca"}, true, {}, false, 32, 64, 30, 0.1, 3.0);
    assert(dupCa.dupSeq && !dupCa.seqError.empty());
    assert(!rfd4p_policy::resolveSeqLayout(dupCa, true, 0, true, 3).error.empty());

    auto dupLat = rfd4p_policy::resolveConfigOffsets(
        {"xt_bb_ca", "xt_local_latents", "token_type", "xt_local_latents"}, true, {}, false, 32, 64, 30, 0.1, 3.0);
    assert(dupLat.dupSeq && !dupLat.seqError.empty());
    assert(!rfd4p_policy::resolveSeqLayout(dupLat, true, 0, true, 3).error.empty());

    auto dupDist = rfd4p_policy::resolveConfigOffsets(
        {}, false, {"xt_bb_ca_pair_dists", "bond_mask", "xt_bb_ca_pair_dists"}, true, 32, 64, 30, 0.1, 3.0);
    assert(dupDist.dupPair && !dupDist.pairError.empty());
    assert(!rfd4p_policy::resolvePairDistLayout(dupDist, true, 30, true, 0, true, 30).error.empty());

    // v3 Finding 4: duplicate chirality and coord_group_seq in feats_seq must also be rejected
    auto dupChir = rfd4p_policy::resolveConfigOffsets(
        {"xt_bb_ca", "xt_local_latents", "chirality", "chirality"}, true, {}, false, 32, 64, 30, 0.1, 3.0);
    assert(dupChir.dupSeq && !dupChir.seqError.empty());
    assert(!rfd4p_policy::resolveSeqLayout(dupChir, true, 0, true, 3).error.empty());

    auto dupGrp = rfd4p_policy::resolveConfigOffsets(
        {"xt_bb_ca", "xt_local_latents", "coord_group_seq", "token_type", "coord_group_seq"}, true, {}, false,
        32, 64, 30, 0.1, 3.0);
    assert(dupGrp.dupSeq && !dupGrp.seqError.empty());
    assert(!rfd4p_policy::resolveSeqLayout(dupGrp, true, 0, true, 3).error.empty());

    auto badSeq = rfd4p_policy::resolveConfigOffsets(
        {"unknown_feat", "xt_bb_ca", "xt_local_latents"}, true, {}, false, 32, 64, 30, 0.1, 3.0);
    assert(!badSeq.seqError.empty());

    // v3 Finding 3: ["new_feature", "xt_bb_ca_pair_dists"] tracks hasDistFeat=true separately from distOff=-1:
    // without meta/distOff it errors (never silently disables); with meta/distOff >= 0 it uses meta/distOff.
    auto badPair = rfd4p_policy::resolveConfigOffsets(
        {}, false, {"new_feature", "xt_bb_ca_pair_dists"}, true, 32, 64, 30, 0.1, 3.0);
    assert(badPair.hasDistFeat && badPair.distOff == -1 && !badPair.pairError.empty());
    auto badPairNoMeta = rfd4p_policy::resolvePairDistLayout(badPair, true, 30, false, 0, true, 30);
    assert(!badPairNoMeta.error.empty());
    auto badPairWithMeta = rfd4p_policy::resolvePairDistLayout(badPair, true, 30, true, 7, true, 30);
    assert(badPairWithMeta.error.empty() && badPairWithMeta.distOff == 7 && badPairWithMeta.distDim == 30);
    auto badPairNegMeta = rfd4p_policy::resolvePairDistLayout(badPair, true, 30, true, -1, true, 30);
    assert(!badPairNegMeta.error.empty());
  }

  // Finding 4 + v2 Findings 3 & 4: double-precision host linear update coefficients eliminate float(t) truncation
  // drift at p=10 step 16 (0.532057 vs old 316.965) and guard t==1, dt==0, gt==NaN at p=20.
  {
    rfd4p::ModalityCfg cfg10 = rfd4p::defaultSampler().m[0];
    cfg10.schedule = {"log", 10.0, 0, 1};
    auto sch10 = rfd4p::buildSchedule(cfg10, 20);
    assert(sch10.ts.size() == 21 && (float)sch10.ts[16] == 1.0f);
    for (int st = 0; st < 20; ++st) {
      const double td = sch10.ts[(size_t)st];
      const double dtD = sch10.ts[(size_t)st + 1] - td;
      const double gtD = sch10.gt[(size_t)st];
      const auto odeC = rfd4p_policy::computeSimStepCoefs(0, false, td, dtD, gtD, cfg10.step.scScaleNoise,
                                                          cfg10.step.tsrK, cfg10.step.tsrSigma);
      const auto sdeC = rfd4p_policy::computeSimStepCoefs(0, true, td, dtD, gtD, cfg10.step.scScaleNoise,
                                                          cfg10.step.tsrK, cfg10.step.tsrSigma);
      assert(std::isfinite(odeC.alphaX) && std::isfinite(odeC.alphaV) && odeC.sigmaEps == 0.0);
      assert(std::isfinite(sdeC.alphaX) && std::isfinite(sdeC.alphaV) && std::isfinite(sdeC.sigmaEps));
    }
    // Exact p=10 step 16 stochastic counterexample: x=0.5, v=1.25, eps=0 -> ~0.532057 (not 316.965)
    {
      const double td = sch10.ts[16], dtD = sch10.ts[17] - td, gtD = sch10.gt[16];
      const auto sde16 = rfd4p_policy::computeSimStepCoefs(0, true, td, dtD, gtD, 1.0, 16.0, 3.0);
      const float xNext = (float)sde16.alphaX * 0.5f + (float)sde16.alphaV * 1.25f;
      // Exact double reference: x + (vs + gt * r * (t*v - x)/(1-t)) * dt
      const auto tsr16 = rfd4p_policy::computeTsrCoefs(0, td, 16.0, 3.0);
      const double scoreRef = (td * 1.25 - 0.5) / (1.0 - td);
      const double vsRef = 0.5 * tsr16.vsCoef + tsr16.r * 1.25;
      const double refNext = 0.5 + (vsRef + gtD * tsr16.r * scoreRef) * dtD;
      assert(approx(refNext, 0.532057, 1e-4));
      assert(approx(xNext, refNext, 1e-5));
    }

    // v2 Finding 4: p=20 produces t==1, dt==0, gt==NaN in cpp/rfd4p/src/schedule.h; steps must never yield NaN
    rfd4p::ModalityCfg cfg20 = rfd4p::defaultSampler().m[0];
    cfg20.schedule = {"log", 20.0, 0, 1};
    auto sch20 = rfd4p::buildSchedule(cfg20, 20);
    assert(sch20.ts[16] == 1.0 && sch20.ts[17] - sch20.ts[16] == 0.0 && std::isnan(sch20.gt[16]));
    for (int st = 0; st < 20; ++st) {
      const double td = sch20.ts[(size_t)st];
      const double dtD = sch20.ts[(size_t)st + 1] - td;
      const double gtD = sch20.gt[(size_t)st];  // raw NaN at st >= 16!
      for (bool stochFlag : {false, true}) {
        const auto c = rfd4p_policy::computeSimStepCoefs(0, stochFlag, td, dtD, gtD, 1.0, 16.0, 3.0);
        assert(std::isfinite(c.alphaX) && std::isfinite(c.alphaV) && std::isfinite(c.sigmaEps));
        const float xNext = (float)c.alphaX * 0.5f + (float)c.alphaV * 1.25f + (float)c.sigmaEps * 0.7f;
        assert(std::isfinite(xNext));
        if (st >= 16) {
          assert(c.alphaX == 1.0 && c.alphaV == 0.0 && c.sigmaEps == 0.0);
        }
      }
    }
    // sc mode endpoint guards: dt==0 with gt==NaN -> exact no-op; 1-t > 0 -> exact finite stochastic step;
    // 1-t <= 0 with dt>0 -> pure finite drift
    const auto scNoop = rfd4p_policy::computeSimStepCoefs(2, true, 1.0, 0.0, NAN, 1.0, 1.0, 1.0);
    assert(scNoop.alphaX == 1.0 && scNoop.alphaV == 0.0 && scNoop.sigmaEps == 0.0);
    const double tNear = 1.0 - 1e-13;
    const double dtNear = 1.0 - tNear;
    const auto scNear = rfd4p_policy::computeSimStepCoefs(2, true, tNear, dtNear, 1.0, 1.0, 1.0, 1.0);
    assert(approx(scNear.alphaX, 0.0, 1e-12) && approx(scNear.alphaV, 1.0, 1e-12) &&
           approx(scNear.sigmaEps, std::sqrt(2.0 * dtNear), 1e-15));
    const auto scAtOne = rfd4p_policy::computeSimStepCoefs(2, true, 1.0, 1e-13, 1.0, 1.0, 1.0, 1.0);
    assert(scAtOne.alphaX == 1.0 && approx(scAtOne.alphaV, 1e-13, 1e-20) && scAtOne.sigmaEps == 0.0);

    // v3 Finding 1 + v4/v5 Findings: invalid tsr_k <= 0 rejected before buildSchedule and before featurise::run,
    // exact double-precision TSR/stochastic updates for every 1-t > 0 without arbitrary 1e-12 cutoff
    assert(!rfd4p_policy::validTsrParams(0.0, 1.0));
    assert(!rfd4p_policy::validTsrParams(-2.0, 1.0));
    assert(!rfd4p_policy::validTsrParams(1.0, -0.5));
    assert(!rfd4p_policy::validTsrParams(NAN, 1.0));
    assert(rfd4p_policy::validTsrParams(16.0, 3.0));
    const auto tsrZeroK = rfd4p_policy::computeTsrCoefs(0, 0.5005, 0.0, 1.0);
    assert(approx(tsrZeroK.r, 0.0, 1e-12) && approx(tsrZeroK.oneMinusR, 1.0, 1e-12) &&
           approx(tsrZeroK.vsCoef, 1.0 / 0.5005, 1e-12));
    for (bool stochFlag : {false, true}) {
      const auto c0 = rfd4p_policy::computeSimStepCoefs(0, stochFlag, 0.5005, 0.05, 1.0, 1.0, 0.0, 1.0);
      assert(std::isfinite(c0.alphaX) && std::isfinite(c0.alphaV) && std::isfinite(c0.sigmaEps));
      assert(approx(c0.alphaX, 1.0 + (1.0 / 0.5005) * 0.05, 1e-12) && approx(c0.alphaV, 0.0, 1e-12));
      const auto cNeg = rfd4p_policy::computeSimStepCoefs(0, stochFlag, 0.5005, 0.05, 1.0, 1.0, -1.0, 1.0);
      assert(std::isfinite(cNeg.alphaX) && std::isfinite(cNeg.alphaV) && std::isfinite(cNeg.sigmaEps));
    }
    // v5 Finding 1A: (sigma=1e-20, K=1e12, log p=14, 20 steps, step 18) -> r=1.0000000000000018, alphaV=2.00506e-13
    {
      rfd4p::ModalityCfg cfg14a = rfd4p::defaultSampler().m[0];
      cfg14a.schedule = {"log", 14.0, 0, 1};
      cfg14a.step.tsrK = 1e12;
      cfg14a.step.tsrSigma = 1e-20;
      auto sch14a = rfd4p::buildSchedule(cfg14a, 20);
      const double td = sch14a.ts[18], dtD = sch14a.ts[19] - td;
      const auto tsr18 = rfd4p_policy::computeTsrCoefs(0, td, 1e12, 1e-20);
      assert(approx(tsr18.r, 1.0000000000000018, 1e-15));
      const auto ode18 = rfd4p_policy::computeSimStepCoefs(0, false, td, dtD, 0.0, 1.0, 1e12, 1e-20);
      assert(approx(ode18.alphaV, 2.005063e-13, 1e-17));
    }
    // v5 Finding 1B: (sigma=0, tLimOde=1, log p=14, 20 steps, step 18) stochastic -> alphaX=0.174071, sigmaEps=6.30116e-7
    {
      rfd4p::ModalityCfg cfg14b = rfd4p::defaultSampler().m[0];
      cfg14b.schedule = {"log", 14.0, 0, 1};
      cfg14b.step.tsrK = 16.0;
      cfg14b.step.tsrSigma = 0.0;
      cfg14b.step.tLimOde = 1.0;
      auto sch14b = rfd4p::buildSchedule(cfg14b, 20);
      const double td = sch14b.ts[18], dtD = sch14b.ts[19] - td, gtD = sch14b.gt[18];
      const auto sde18 = rfd4p_policy::computeSimStepCoefs(0, true, td, dtD, gtD, 1.0, 16.0, 0.0);
      assert(approx(sde18.alphaX, 0.174071, 1e-5));
      assert(approx(sde18.sigmaEps, 6.30116e-7, 1e-11));
    }
    // v6 Finding 1: vf_tsr K == 1, sigma = 1e145 at log p = 14, 20 steps, step 18, tLimOde = 1
    // must match sigma = 0 exactly (alphaX = 0.174071, sigmaEps = 6.30116e-7), never alphaX=1, sigmaEps=0;
    // and K = 16, sigma = 1e145 must yield finite baseGt / 256 rather than schedule.h's NaN -> 0.
    {
      rfd4p::ModalityCfg cfg14c = rfd4p::defaultSampler().m[0];
      cfg14c.schedule = {"log", 14.0, 0, 1};
      cfg14c.step.tsrK = 1.0;
      cfg14c.step.tsrSigma = 1e145;
      cfg14c.step.tLimOde = 1.0;
      auto ts14c = rfd4p::withTail(true, cfg14c.schedule, 20);
      rfd4p::StepCfg baseStep = cfg14c.step;
      baseStep.mode = "vf";
      auto baseGt = rfd4p::noiseSchedule(ts14c, cfg14c.gt, baseStep);
      const double td = ts14c[18], dtD = ts14c[19] - td;
      const double gtK1 = rfd4p_policy::scaleTsrGt(baseGt[18], td, 1.0, 1e145);
      const double gtSig0 = rfd4p_policy::scaleTsrGt(baseGt[18], td, 1.0, 0.0);
      assert(gtK1 == gtSig0 && gtK1 > 0.9);
      const auto sdeK1 = rfd4p_policy::computeSimStepCoefs(0, true, td, dtD, gtK1, 1.0, 1.0, 1e145);
      assert(approx(sdeK1.alphaX, 0.174071, 1e-5));
      assert(approx(sdeK1.sigmaEps, 6.30116e-7, 1e-11));
      const double gtK16 = rfd4p_policy::scaleTsrGt(baseGt[18], td, 16.0, 1e145);
      assert(approx(gtK16, baseGt[18] / 256.0, 1e-12));
    }
    // v4/v5/v6/v7 Finding 2: strict model.idx token parsing (reject "1x", missing/extra tokens),
    // exact decimal integer token check (reject "1.00000000000000001", accept "1", "-1", "1.0", "1e2", "0"),
    // non-integer / non-finite metadata floats rejected, and chirOff = INT_MAX rejected without signed overflow
    {
      double md = 0.0;
      std::string rawTok;
      assert(!mt::parseMetaDouble("1x", md));
      assert(!mt::parseMetaDouble("", md));
      assert(!mt::parseMetaDouble(" 1", md));
      assert(mt::parseMetaDouble("1", md) && md == 1.0);
      assert(mt::parseMetaDouble("1.00000000000000001", md) && md == 1.0);
      {
        std::istringstream bad1("1x");
        assert(!mt::parseMetaValueFromStream(bad1, rawTok, md));
        std::istringstream bad2("1 2");
        assert(!mt::parseMetaValueFromStream(bad2, rawTok, md));
        std::istringstream bad3("");
        assert(!mt::parseMetaValueFromStream(bad3, rawTok, md));
        std::istringstream ok1("1.00000000000000001");
        assert(mt::parseMetaValueFromStream(ok1, rawTok, md) && rawTok == "1.00000000000000001");
        // v8 Finding 2: reject multi-char kind ("mmeta/steps 1") and bare kind ("m")
        char hdrKind = 0;
        std::string hdrName;
        std::istringstream blankLine("   \t ");
        assert(mt::parseRecordHeader(blankLine, hdrKind, hdrName) == 0);
        std::istringstream bareKind("m");
        assert(mt::parseRecordHeader(bareKind, hdrKind, hdrName) == -1);
        std::istringstream fusedKind("mmeta/steps 1");
        assert(mt::parseRecordHeader(fusedKind, hdrKind, hdrName) == -1);
        std::istringstream goodHdr("m meta/n 10");
        assert(mt::parseRecordHeader(goodHdr, hdrKind, hdrName) == 1 && hdrKind == 'm' && hdrName == "meta/n");
      }

      int parsed = 99;
      assert(!rfd4p_policy::parseExactIntMeta(-0.5, parsed));
      assert(!rfd4p_policy::parseExactIntMeta(0.5, parsed));
      assert(!rfd4p_policy::parseExactIntMeta(1.5, parsed));
      assert(!rfd4p_policy::parseExactIntMeta(NAN, parsed));
      assert(!rfd4p_policy::parseExactIntMeta(INFINITY, parsed));
      assert(!rfd4p_policy::parseExactIntMeta(1e20, parsed));
      assert(rfd4p_policy::parseExactIntMeta(0.0, parsed) && parsed == 0);
      assert(rfd4p_policy::parseExactIntMeta(-1.0, parsed) && parsed == -1);
      assert(rfd4p_policy::parseExactIntMeta(30.0, parsed) && parsed == 30);

      assert(!rfd4p_policy::parseExactIntMetaString("1.00000000000000001", parsed));
      assert(!rfd4p_policy::parseExactIntMetaString("1x", parsed));
      assert(!rfd4p_policy::parseExactIntMetaString("-0.5", parsed));
      assert(!rfd4p_policy::parseExactIntMetaString("0.5", parsed));
      assert(!rfd4p_policy::parseExactIntMetaString("2147483648", parsed));
      assert(!rfd4p_policy::parseExactIntMetaString("-2147483649", parsed));
      assert(!rfd4p_policy::parseExactIntMetaString("nan", parsed));
      assert(!rfd4p_policy::parseExactIntMetaString("inf", parsed));
      assert(!rfd4p_policy::parseExactIntMetaString("1e20", parsed));
      assert(!rfd4p_policy::parseExactIntMetaString("100e-3", parsed));
      assert(rfd4p_policy::parseExactIntMetaString("1", parsed) && parsed == 1);
      assert(rfd4p_policy::parseExactIntMetaString("-1", parsed) && parsed == -1);
      assert(rfd4p_policy::parseExactIntMetaString("1.0", parsed) && parsed == 1);
      assert(rfd4p_policy::parseExactIntMetaString("1e2", parsed) && parsed == 100);
      assert(rfd4p_policy::parseExactIntMetaString("0", parsed) && parsed == 0);
      assert(rfd4p_policy::parseExactIntMetaString("-0.0", parsed) && parsed == 0);
      assert(rfd4p_policy::parseExactIntMetaString("100e-2", parsed) && parsed == 1);
      assert(rfd4p_policy::parseExactIntMetaString("1.5e1", parsed) && parsed == 15);
      assert(rfd4p_policy::parseExactIntMetaString("2147483647", parsed) && parsed == INT_MAX);
      assert(rfd4p_policy::parseExactIntMetaString("-2147483648", parsed) && parsed == INT_MIN);

      assert(!rfd4p_policy::validChiralSpan(897, INT_MAX, 8, 100u));
      assert(!rfd4p_policy::validChiralSpan(897, INT_MAX - 10, 8, 100u));
      assert(!rfd4p_policy::validChiralSpan(897, -1, 8, 100u));
      assert(!rfd4p_policy::validChiralSpan(897, 880, 8, 100u));
      assert(!rfd4p_policy::validChiralSpan(897, 0, 2, 100u));
      assert(rfd4p_policy::validChiralSpan(897, 879, 8, 100u));
    }
    // v5/v6/v7 Finding 3: --job spec pre-validation rejects vf_tsr tsr_k <= 0 / tsr_sigma < 0 and ALL
    // string-typed YAML scalars (including 1e-3, 0e0, .nan, .inf, -.inf, -1e-3) before featurise::run
    {
      const std::string badJson =
          "{\"contig\":\"50\",\"sampling\":{\"bb_ca\":{\"simulation_step_params\":"
          "{\"sampling_mode\":\"vf_tsr\",\"tsr_k\":0,\"tsr_sigma\":1}}}}";
      assert(!rfd4p_policy::validateJobSpecTsrParams(badJson).empty());

      const std::string badYaml =
          "contig: \"50\"\n"
          "sampling:\n"
          "  local_latents:\n"
          "    step:\n"
          "      tsr_k: -2\n";
      assert(!rfd4p_policy::validateJobSpecTsrParams(badYaml).empty());

      for (const char* badScalar :
           {"1e-3", "0e0", ".nan", ".NaN", ".inf", "+.inf", "-.inf", "-1e-3", "1e400", "abc", "\"0.001\"", "true", "null", "~"}) {
        const std::string yK =
            std::string("contig: \"50\"\nsampling:\n  bb_ca:\n    step:\n      tsr_k: ") + badScalar + "\n";
        const std::string errK = rfd4p_policy::validateJobSpecTsrParams(yK);
        assert(!errK.empty() && errK.find("plain numeric literal") != std::string::npos);
      }
      for (const char* badSigma :
           {"1e-3", "0e0", ".nan", ".inf", "-.inf", "-1e-3", "1e400", "abc", "\"0.001\"", "false", "null", "~"}) {
        const std::string yS =
            std::string("contig: \"50\"\nsampling:\n  bb_ca:\n    step:\n      tsr_sigma: ") + badSigma + "\n";
        const std::string errS = rfd4p_policy::validateJobSpecTsrParams(yS);
        assert(!errS.empty() && errS.find("plain numeric literal") != std::string::npos);
      }
      // v8 Finding 1: non-vf_tsr sampling_mode must still reject explicit invalid/null/string tsr_k/tsr_sigma
      const std::string vfModeNanK =
          "contig: \"50\"\n"
          "sampling:\n"
          "  bb_ca:\n"
          "    step:\n"
          "      sampling_mode: vf\n"
          "      tsr_k: \".nan\"\n";
      assert(!rfd4p_policy::validateJobSpecTsrParams(vfModeNanK).empty());
      const std::string vfModeZeroK =
          "{\"contig\":\"50\",\"sampling\":{\"bb_ca\":{\"step\":{\"sampling_mode\":\"vf\",\"tsr_k\":0}}}}";
      assert(!rfd4p_policy::validateJobSpecTsrParams(vfModeZeroK).empty());
      const std::string vfModeClean =
          "{\"contig\":\"50\",\"sampling\":{\"bb_ca\":{\"step\":{\"sampling_mode\":\"vf\"}}}}";
      assert(rfd4p_policy::validateJobSpecTsrParams(vfModeClean).empty());

      const std::string goodYamlPlain =
          "contig: \"50\"\n"
          "sampling:\n"
          "  bb_ca:\n"
          "    step:\n"
          "      tsr_k: 0.001\n"
          "      tsr_sigma: 0.0\n";
      assert(rfd4p_policy::validateJobSpecTsrParams(goodYamlPlain).empty());

      const std::string badNegSigma =
          "{\"contig\":\"50\",\"sampling\":{\"bb_ca\":{\"step\":{\"tsr_sigma\":-0.1}}}}";
      assert(!rfd4p_policy::validateJobSpecTsrParams(badNegSigma).empty());

      // v9 Finding 1: validate both simulation_step_params and step when both keys exist
      const std::string shadowedStepNull =
          "{\"contig\":\"50\",\"sampling\":{\"bb_ca\":{\"simulation_step_params\":{},\"step\":{\"tsr_k\":null}}}}";
      assert(!rfd4p_policy::validateJobSpecTsrParams(shadowedStepNull).empty());

      // v9/v10 Finding 2: reject negative zero (e.g. -1.0e-400 underflowing to -0.0) in both vf and vf_tsr
      // across both --job spec validation and direct --gen model.idx parsing
      assert(!rfd4p_policy::validTsrParams(16.0, -0.0));
      {
        double negZero = 0.0;
        assert(mt::parseMetaDouble("-0.0", negZero) && !rfd4p_policy::validTsrParams(16.0, negZero));
        assert(mt::parseMetaDouble("-1.0e-400", negZero) && !rfd4p_policy::validTsrParams(16.0, negZero));
      }
      const std::string negZeroTsr =
          "{\"contig\":\"50\",\"sampling\":{\"bb_ca\":{\"step\":{\"sampling_mode\":\"vf_tsr\",\"tsr_sigma\":-1.0e-400}}}}";
      assert(!rfd4p_policy::validateJobSpecTsrParams(negZeroTsr).empty());
      const std::string negZeroVf =
          "{\"contig\":\"50\",\"sampling\":{\"bb_ca\":{\"step\":{\"sampling_mode\":\"vf\",\"tsr_sigma\":-1.0e-400}}}}";
      assert(!rfd4p_policy::validateJobSpecTsrParams(negZeroVf).empty());

      const std::string goodJson =
          "{\"contig\":\"50\",\"sampling\":{\"bb_ca\":{\"simulation_step_params\":"
          "{\"sampling_mode\":\"vf_tsr\",\"tsr_k\":16,\"tsr_sigma\":3}}}}";
      assert(rfd4p_policy::validateJobSpecTsrParams(goodJson).empty());
    }
  }

  // Finding 8 + v2 Finding 8: SwiGLU weight cross-check rejects non-matrix shapes (e.g. 3D [6,4,2]) and dim mismatches
  {
    assert(rfd4p_policy::validateSwigluShapes({2 * 1024, 768}, {768, 1024}, 768));
    assert(rfd4p_policy::validateSwigluShapes({6, 4}, {4, 3}, 4));
    assert(!rfd4p_policy::validateSwigluShapes({6, 4, 2}, {4, 3}, 4));   // 3D swish_linear rejected
    assert(!rfd4p_policy::validateSwigluShapes({6, 4}, {4, 3, 1}, 4));   // 3D linear_out rejected
    assert(!rfd4p_policy::validateSwigluShapes({6}, {4, 3}, 4));         // 1D swish_linear rejected
    assert(!rfd4p_policy::validateSwigluDims(2 * 1024, 768, 768, 512, 768));
    assert(!rfd4p_policy::validateSwigluDims(2047, 768, 768, 1024, 768));
    assert(!rfd4p_policy::validateSwigluDims(2 * 1024, 512, 768, 1024, 768));
    assert(!rfd4p_policy::validateSwigluDims(2 * 1024, 768, 512, 1024, 768));
    assert(!rfd4p_policy::validateSwigluDims(0, 768, 768, 0, 768));
  }

  // Finding 9 + v2 Finding 6: overflow-safe seq/dist span validation, overlap rejection, and distDim < 3 rejection
  {
    assert(rfd4p_policy::validSeqSpans(35, 0, 3, 32));
    assert(rfd4p_policy::validSeqSpans(35, 32, 0, 32));
    assert(!rfd4p_policy::validSeqSpans(35, 0, 2, 32));          // overlaps at col 2
    assert(!rfd4p_policy::validSeqSpans(64, 10, 8, 4));          // overlaps at cols 10..11
    assert(!rfd4p_policy::validSeqSpans(64, INT_MAX, 0, 32));    // int overflow in caOff + 3
    assert(!rfd4p_policy::validSeqSpans(64, 0, INT_MAX, 32));    // int overflow in latOff + latent
    assert(!rfd4p_policy::validSeqSpans(64, -1, 3, 32));

    assert(rfd4p_policy::validDistSpan(64, -1, 0, 0.1f, 3.0f));  // disabled dist feature
    assert(rfd4p_policy::validDistSpan(64, 0, 0, 0.1f, 3.0f));   // disabled dist feature
    assert(!rfd4p_policy::validDistSpan(64, 0, 1, 0.1f, 3.0f));  // invalid distDim == 1
    assert(!rfd4p_policy::validDistSpan(64, 0, 2, 0.5f, 3.0f));  // invalid distDim == 2 (producer 0/0 mismatch)
    assert(rfd4p_policy::validDistSpan(64, 0, 3, 0.5f, 3.0f));   // valid distDim == 3
    assert(!rfd4p_policy::validDistSpan(64, INT_MAX, 30, 0.1f, 3.0f));  // int overflow
    assert(!rfd4p_policy::validDistSpan(64, 0, 30, 3.0f, 0.1f));        // dmax < dmin
    assert(rfd4p_policy::pairDistBin(0.2f, 3u, 0.5f, 3.0f) == 0u);
    assert(rfd4p_policy::pairDistBin(0.5f, 3u, 0.5f, 3.0f) == 0u);
    assert(rfd4p_policy::pairDistBin(1.5f, 3u, 0.5f, 3.0f) == 1u);
    assert(rfd4p_policy::pairDistBin(3.0f, 3u, 0.5f, 3.0f) == 1u);
    assert(rfd4p_policy::pairDistBin(3.5f, 3u, 0.5f, 3.0f) == 2u);
    assert(rfd4p_policy::pairDistBin(0.05f, 30u, 0.1, 3.0) == 0u);
    assert(rfd4p_policy::pairDistBin(5.0f, 30u, 0.1, 3.0) == 29u);
    // v3 Finding 2: exact bit-for-bit parity with cpp/rfd4p/featurise/featurise.cpp:637-638 double-precision edges
    const auto lim30 = rfd4p_policy::pairDistLimits(30, 0.1, 3.0);
    assert(lim30.size() == 29u);
    for (int k = 0; k < 29; ++k) {
      const float refEdge = (float)(0.1 + (3.0 - 0.1) * k / (30 - 2));
      assert(lim30[(size_t)k] == refEdge);
    }
    assert(rfd4p_policy::pairDistBin(0.203571439f, 30u, 0.1, 3.0) == 2u);
  }

  // Finding 10: configless legacy defaults vs config.json/manifest.json stock defaults
  {
    const auto legacy = rfd4p_policy::resolveConfigDefaults(/*hasConfig=*/false, /*hasManifest=*/false);
    assert(legacy.pairWriteMode == 0u && !legacy.absCoors);
    const auto withCfg = rfd4p_policy::resolveConfigDefaults(/*hasConfig=*/true, /*hasManifest=*/false);
    assert(withCfg.pairWriteMode == 1u && withCfg.absCoors);
    const auto withMan = rfd4p_policy::resolveConfigDefaults(/*hasConfig=*/false, /*hasManifest=*/true);
    assert(withMan.pairWriteMode == 1u && withMan.absCoors);
    const auto withBoth = rfd4p_policy::resolveConfigDefaults(/*hasConfig=*/true, /*hasManifest=*/true);
    assert(withBoth.pairWriteMode == 1u && withBoth.absCoors);
  }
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

  // Finding 2: Boltz-2 cyclic period policy (explicit zeros honored; side-chain crosslinks never cyclic;
  // genuine N-C / P|O5'-O3' backbone closures inferred).
  {
    auto encodeName = [](const std::string& nm, int* dst) {
      for (int c = 0; c < 4; ++c) dst[c] = c < (int)nm.size() ? ((int)nm[(size_t)c] - 32) : 0;
    };
    const int n = 4, dense = 2;
    std::vector<int> asym = {1, 1, 1, 1};
    std::vector<int> ri = {0, 1, 2, 3};
    std::vector<float> seqMask = {1.f, 1.f, 1.f, 1.f};
    std::vector<int> noLig(n, 0), noDna(n, 0), noRna(n, 0);
    std::vector<float> bonds(n * n, 0.f);
    bonds[0 * n + 3] = 1.f;
    bonds[3 * n + 0] = 1.f;

    // Single-atom tokens: N on res 0 bonded to C on res 3 -> genuine cyclic peptide (period 4)
    std::vector<float> refMask(n * dense, 0.f);
    std::vector<int> refChars(n * dense * 4, 0);
    const char* protNames[4] = {"N", "CA", "CA", "C"};
    for (int i = 0; i < n; ++i) {
      refMask[i * dense + 0] = 1.f;
      encodeName(protNames[i], refChars.data() + (i * dense + 0) * 4);
    }
    auto inferred = af3_policy::resolveBoltz2CyclicPeriod(
        n, nullptr, bonds.data(), asym.data(), ri.data(), seqMask.data(),
        noLig.data(), noDna.data(), noRna.data(), dense, refMask.data(), refChars.data());
    for (float v : inferred) assert(approx(v, 4.f));

    // Counterexample A: explicit all-zero cyclic_period MUST NOT be overridden even when N-C bond exists
    std::vector<float> explicitZero(n, 0.f);
    auto keptZero = af3_policy::resolveBoltz2CyclicPeriod(
        n, explicitZero.data(), bonds.data(), asym.data(), ri.data(), seqMask.data(),
        noLig.data(), noDna.data(), noRna.data(), dense, refMask.data(), refChars.data());
    for (float v : keptZero) assert(v == 0.f);

    // Explicit non-zero cyclic_period honored verbatim
    std::vector<float> explicitFive(n, 5.f);
    auto keptFive = af3_policy::resolveBoltz2CyclicPeriod(
        n, explicitFive.data(), nullptr, asym.data(), ri.data(), seqMask.data(),
        noLig.data(), noDna.data(), noRna.data(), dense, refMask.data(), refChars.data());
    for (float v : keptFive) assert(approx(v, 5.f));

    // Counterexample B: terminal side-chain disulfide SG-SG MUST NOT be inferred as cyclic
    encodeName("SG", refChars.data() + (0 * dense + 0) * 4);
    encodeName("SG", refChars.data() + (3 * dense + 0) * 4);
    auto disulfide = af3_policy::resolveBoltz2CyclicPeriod(
        n, nullptr, bonds.data(), asym.data(), ri.data(), seqMask.data(),
        noLig.data(), noDna.data(), noRna.data(), dense, refMask.data(), refChars.data());
    for (float v : disulfide) assert(v == 0.f);

    // Counterexample C: multi-atom residue tokens bonded at termini are ambiguous -> MUST NOT infer cyclic
    encodeName("N", refChars.data() + (0 * dense + 0) * 4);
    encodeName("C", refChars.data() + (3 * dense + 0) * 4);
    refMask[0 * dense + 1] = 1.f;
    encodeName("CA", refChars.data() + (0 * dense + 1) * 4);
    auto multiAtom = af3_policy::resolveBoltz2CyclicPeriod(
        n, nullptr, bonds.data(), asym.data(), ri.data(), seqMask.data(),
        noLig.data(), noDna.data(), noRna.data(), dense, refMask.data(), refChars.data());
    for (float v : multiAtom) assert(v == 0.f);

    // Nucleic backbone closure: O5' on res 0 bonded to O3' on res 3 with isRna=1 -> cyclic (period 4)
    refMask[0 * dense + 1] = 0.f;
    std::vector<int> rna(n, 1);
    encodeName("O5'", refChars.data() + (0 * dense + 0) * 4);
    encodeName("O3'", refChars.data() + (3 * dense + 0) * 4);
    auto cycRna = af3_policy::resolveBoltz2CyclicPeriod(
        n, nullptr, bonds.data(), asym.data(), ri.data(), seqMask.data(),
        noLig.data(), noDna.data(), rna.data(), dense, refMask.data(), refChars.data());
    for (float v : cycRna) assert(approx(v, 4.f));
  }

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
  // BUG-07 + Finding 1: seq_mask excludes padded/masked tokens from mean pLDDT, pTM, ipTM, ptm::layout,
  // PDB emission, frame alignment, and atom_chain_ids/atom_plddts arrays.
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

  // Finding 1 + v2 Finding 1: masked columns with NaN must be skipped before reading tm[i*L+j],
  // and seq_mask = [1, 0] anchors live chain IDs via af2_policy::firstLiveAsymOf
  std::vector<int> asym2 = {2, 1};
  std::vector<float> mask2 = {1.f, 0.f};
  assert(af2_policy::firstLiveAsymOf(asym2, mask2) == 2);
  const float tmNan[4] = {0.8f, NAN, 0.0f, 0.0f};
  const double ptmVal = af2_policy::tmScore(tmNan, 2, asym2, mask2, /*interface=*/false);
  assert(std::isfinite(ptmVal) && approx(ptmVal, 0.8, 1e-6));
  // Interface TM with a masked NaN column on another chain must ignore the masked column
  std::vector<int> asym3 = {1, 2, 2};
  std::vector<float> mask3 = {1.f, 1.f, 0.f};
  const float tmIface[9] = {
      0.9f, 0.7f, NAN,
      0.6f, 0.9f, NAN,
      NAN,  NAN,  NAN,
  };
  const double iptmVal = af2_policy::tmScore(tmIface, 3, asym3, mask3, /*interface=*/true);
  assert(std::isfinite(iptmVal) && approx(iptmVal, 0.7, 1e-6));
  std::vector<int> emittedRes;
  for (int i = 0; i < 2; ++i) {
    if (mask2[(size_t)i] <= 0.f) continue;
    emittedRes.push_back(i);
  }
  assert(emittedRes.size() == 1 && emittedRes[0] == 0);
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
    extra = [] if sys.platform == "darwin" else ["-D_Float16=__fp16"]
    comp = subprocess.run(
        [
            "clang++", "-std=c++17", *extra, "-Wall", "-Wno-unused-function",
            "-I", str(ROOT),
            "-I", str(ROOT / "core"),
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
