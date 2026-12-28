// AlphaFold 2's amber relax on Metal: cpp/relax's procedure over this port's backend (relax_backend.h, relax.metal).
// cf-af2 --relax relaxes the fold it has just made; `cf-af2 --relax-pdb=<in.pdb> --out=<out.pdb>` relaxes any predicted
// protein PDB, as colabfold-cuda's omm-relax does, with its flags and its one line of JSON (af2/relax_gate.py reads it):
//   cf-af2 --relax-pdb=<in.pdb> --out=<out.pdb> [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]
//   cf-af2 --relax-check=<clean.pdb>    the device's energy and forces against the host's in double, on a cleaned
//                                       structure jittered so the restraints pull (colabfold-cuda's test_gpu)
#include "pipeline.h"
#include "lbfgs/lbfgs.cpp"   // (OpenMM's bundled liblbfgs, MIT: one unit with the relax)
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>

extern const char* PORT_SOURCE;

namespace omm_relax {
std::string relaxPdbText(const std::string& pdb, int maxOuter, int maxIterations, unsigned seed, std::string& summary) {
    return relaxToPdbText(pdb, maxOuter, maxIterations, seed, summary);
}

static std::string readFile(const std::string& path) {
    std::ifstream f(path); if (!f) fail("cannot read " + path);
    return std::string((std::istreambuf_iterator<char>(f)), {});
}

int relaxCheck(const std::string& path) {
    System S = buildSystem(readPdb(readFile(path)));
    std::vector<char> rs(S.n); for (int i = 0; i < S.n; i++) rs[i] = S.heavy[i];
    std::vector<double> x = S.x; std::mt19937 g(1); std::normal_distribution<double> N(0, 0.005); for (auto& v : x) v += N(g);
    std::vector<double> fh(3 * S.n), fd(3 * S.n);
    Energies E = energyHost(S, x.data(), fh.data(), rs, S.x, 4184.0);
    DeviceSystem G; G.setup(S, rs, S.x, 4184.0);
    double ed = G.evaluate(x.data(), fd.data());
    auto t0 = std::chrono::steady_clock::now(); for (int r = 0; r < 50; r++) ed = G.evaluate(x.data(), fd.data());
    const double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3 / 50;
    double s1 = 0, s2 = 0; for (int i = 0; i < 3 * S.n; i++) { s1 += (fd[i] - fh[i]) * (fd[i] - fh[i]); s2 += fh[i] * fh[i]; }
    const double relRms = s2 > 0.0 ? std::sqrt(s1 / s2) : (s1 > 0.0 ? INFINITY : 0.0);
    printf("{\"atoms\": %d, \"energy_host\": %.4f, \"energy_device\": %.4f, \"force_rel_rms\": %.3e, \"ms_per_evaluation\": %.3f}\n",
           S.n, E.total(), ed, relRms, ms);
    return 0;
}
}  // namespace omm_relax

// cf-af2 --relax-pdb / --relax-check (main.mm hands these here before anything else: no weights, no featuriser)
int relaxMain(int argc, char** argv) {
    using namespace omm_relax;
    mt::setSource("af2", PORT_SOURCE);
    std::string in, out, check; RelaxOptions opt;
    const char* usage = "usage: cf-af2 --relax-pdb=<in.pdb> --out=<out.pdb> [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]\n"
                        "       cf-af2 --relax-check=<clean.pdb>\n";
    auto parseInt = [](const std::string& s, const char* flag, int lo, int& dst) -> bool {
        if (s.empty()) { fprintf(stderr, "Error: %s: empty integer\n", flag); return false; }
        errno = 0; char* end = nullptr; long long v = std::strtoll(s.c_str(), &end, 10);
        if (errno != 0 || end == s.c_str() || *end != '\0' || v < lo || v > INT_MAX) {
            fprintf(stderr, "Error: %s: invalid integer '%s' (expected >= %d)\n", flag, s.c_str(), lo); return false;
        }
        dst = (int)v; return true;
    };
    auto parseUInt = [](const std::string& s, const char* flag, unsigned& dst) -> bool {
        if (s.empty() || s[0] == '-' || s[0] == '+') { fprintf(stderr, "Error: %s: invalid unsigned integer '%s'\n", flag, s.c_str()); return false; }
        errno = 0; char* end = nullptr; unsigned long long v = std::strtoull(s.c_str(), &end, 10);
        if (errno != 0 || end == s.c_str() || *end != '\0' || v > UINT_MAX) {
            fprintf(stderr, "Error: %s: invalid unsigned integer '%s'\n", flag, s.c_str()); return false;
        }
        dst = (unsigned)v; return true;
    };
    auto parseDbl = [](const std::string& s, const char* flag, double lo, double& dst) -> bool {
        if (s.empty()) { fprintf(stderr, "Error: %s: empty number\n", flag); return false; }
        errno = 0; char* end = nullptr; double v = std::strtod(s.c_str(), &end);
        if (errno != 0 || end == s.c_str() || *end != '\0' || !std::isfinite(v) || v < lo) {
            fprintf(stderr, "Error: %s: invalid number '%s'\n", flag, s.c_str()); return false;
        }
        dst = v; return true;
    };
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto match = [&](const char* k, std::string& v) { size_t m = strlen(k); if (a.compare(0, m, k) == 0) { v = a.substr(m); return true; } return false; };
        std::string v;
        if (match("--relax-pdb=", v)) in = v;
        else if (match("--relax-check=", v)) check = v;
        else if (match("--out=", v)) out = v;
        else if (match("--max-outer=", v)) { if (!parseInt(v, "--max-outer", 0, opt.maxOuter)) return 1; }
        else if (match("--seed=", v)) { if (!parseUInt(v, "--seed", opt.seed)) return 1; }
        else if (match("--max-iterations=", v)) { if (!parseInt(v, "--max-iterations", 0, opt.maxIterations)) return 1; }
        else if (match("--tolerance=", v)) { if (!parseDbl(v, "--tolerance", 0.0, opt.tolerance)) return 1; }
        else { fprintf(stderr, "Error: unknown argument %s\n%s", argv[i], usage); return 1; }
    }
    try {
        if (!check.empty()) return relaxCheck(check);
        if (in.empty() || out.empty()) { fprintf(stderr, "%s", usage); return 1; }
        const std::string text = readFile(in);
        auto t0 = std::chrono::steady_clock::now();
        RelaxResult r = relaxProtein(readPdb(text), opt);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        {
            std::ofstream os(out);
            os << writePdb(r.relaxed);
            if (!os.flush() || !os) { fprintf(stderr, "Error: cannot write %s\n", out.c_str()); return 1; }
        }
        printf("{\"initial_energy\": %.4f, \"final_energy\": %.4f, \"rmsd\": %.4f, \"passes\": %d, \"evaluations\": %d, \"residues_with_violations\": %d, \"excluded\": %d, \"seconds\": %.3f}\n",
               r.einit, r.efinal, r.rmsd, r.passes, r.evaluations, r.violatingResidues, r.excluded, dt);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
