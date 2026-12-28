// AlphaFold 2's amber relax on Metal: cpp/relax's procedure over this port's backend (relax_backend.h, relax.metal).
// cf-af2 --relax relaxes the fold it has just made; `cf-af2 --relax-pdb=<in.pdb> --out=<out.pdb>` relaxes any predicted
// protein PDB, as colabfold-cuda's omm-relax does, with its flags and its one line of JSON (af2/relax_gate.py reads it):
//   cf-af2 --relax-pdb=<in.pdb> --out=<out.pdb> [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]
//   cf-af2 --relax-check=<clean.pdb>    the device's energy and forces against the host's in double, on a cleaned
//                                       structure jittered so the restraints pull (colabfold-cuda's test_gpu)
#include "pipeline.h"
#include "lbfgs/lbfgs.cpp"   // (OpenMM's bundled liblbfgs, MIT: one unit with the relax)
#include <chrono>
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
    printf("{\"atoms\": %d, \"energy_host\": %.4f, \"energy_device\": %.4f, \"force_rel_rms\": %.3e, \"ms_per_evaluation\": %.3f}\n",
           S.n, E.total(), ed, std::sqrt(s1 / s2), ms);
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
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i]; auto val = [&](const char* k) { size_t m = strlen(k); return a.compare(0, m, k) == 0 ? a.substr(m) : std::string(); };
        if (!val("--relax-pdb=").empty()) in = val("--relax-pdb=");
        else if (!val("--relax-check=").empty()) check = val("--relax-check=");
        else if (!val("--out=").empty()) out = val("--out=");
        else if (!val("--max-outer=").empty()) opt.maxOuter = std::stoi(val("--max-outer="));
        else if (!val("--seed=").empty()) opt.seed = std::stoul(val("--seed="));
        else if (!val("--max-iterations=").empty()) opt.maxIterations = std::stoi(val("--max-iterations="));
        else if (!val("--tolerance=").empty()) opt.tolerance = std::stod(val("--tolerance="));
        else { fprintf(stderr, "Error: unknown argument %s\n%s", argv[i], usage); return 1; }
    }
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
}
