// AlphaFold 2's amber relax, the Metal backend: what cpp/relax's shared code asks of a backend (cpp/relax/README.md,
// "A backend") - DeviceSystem, DeviceHydrogens, DeviceLbfgs and deviceClashes - over relax.metal's kernels, the design
// colabfold-cuda's omm/relax runs: float on the device (positions as displacements from a fixed start), the partial
// sums added on the host in double. Memory is shared, so the host reads the sums and writes the positions in place,
// between a sync and the next dispatch.
#pragma once
#include "relax.h"
#include "lbfgs_run.h"
#include "core.h"
#include "kernels.h"
#include <array>

namespace omm_relax {

constexpr int RX_EXW = 128;   // the exclusion mask's window (relax.metal's RX_EXW)

// the tiles of n atoms in rows of [I, the first J, how many, 0]: every I <= J, or those with a block flagged in need
// (a mobile atom's). Rows as colabfold-cuda's tileList: one tile a row below ~3000 tiles, two to ~20000, three above
inline std::vector<int> rxTileList(int n, const std::vector<char>* need = nullptr) {
    const int nb = (n + 31) / 32; std::vector<char> nd(nb, need ? 0 : 1);
    if (need) { for (int i = 0; i < n; i++) if ((*need)[i]) nd[i / 32] = 1; }
    long long all = 0; for (int a = 0; a < nb; a++) for (int b = a; b < nb; b++) all += nd[a] || nd[b];
    const int ROW = 1 + (all >= 3000) + (all >= 20000);
    std::vector<int> t;
    auto push = [&](int a, int first, int cnt) { t.insert(t.end(), {a, first, cnt, 0}); };
    for (int a = 0; a < nb; a++) {
        int first = -1, cnt = 0;
        for (int b = a; b < nb; b++) {
            if (!(nd[a] || nd[b])) { if (cnt) push(a, first, cnt); cnt = 0; continue; }
            if (!cnt) first = b; cnt++;
            if (cnt == ROW) { push(a, first, cnt); cnt = 0; }
        }
        if (cnt) push(a, first, cnt);
    }
    return t;
}
inline std::vector<RxBond> rxBonds(const std::vector<Bond>& v) { std::vector<RxBond> o; for (const Bond& b : v) o.push_back({b.i, b.j, (float)b.r0, (float)b.k}); return o; }
inline std::vector<RxAngle> rxAngles(const std::vector<Angle>& v) { std::vector<RxAngle> o; for (const Angle& a : v) o.push_back({a.i, a.j, a.l, (float)a.th0, (float)a.k}); return o; }
inline std::vector<RxTorsion> rxTorsions(const std::vector<Torsion>& v) { std::vector<RxTorsion> o; for (const Torsion& t : v) o.push_back({t.i, t.j, t.l, t.m, (float)t.per, (float)t.phase, (float)t.k}); return o; }

// What an evaluation shares: the start x0 and the displacement x in, forces f and the energy's partial sums out
struct MetalEval {
    int n = 0; std::vector<double> base;   // (x0 as the host gave it)
    float *x0 = nullptr, *x = nullptr, *f = nullptr, *xf = nullptr, *box = nullptr, *eTiles = nullptr, *eTerms = nullptr;
    RxTermsArgs terms{}; int termGroups = 0, ntiles = 0; int* tiles = nullptr;
    std::vector<const void*> owned;
    MetalEval() = default; MetalEval(const MetalEval&) = delete; MetalEval& operator=(const MetalEval&) = delete;
    virtual ~MetalEval() { mt::sync(); for (const void* p : owned) mt::release(p); }   // (a resident server relaxes job after job: nothing kept)
    template <class T> T* alloc(size_t k) { T* d = mt::allocT<T>(std::max<size_t>(1, k)); owned.push_back(d); return d; }
    template <class T> T* up(const std::vector<T>& v) { T* d = alloc<T>(v.size()); if (!v.empty()) mt::upload(d, v.data(), v.size() * sizeof(T)); return d; }
    template <class T> T* hostOf(T* d) { return (T*)mt::host(d); }
    // n atoms starting at start (3n, nm): x0 = start (float), the displacement zero
    void init(int atoms, const std::vector<double>& start) {
        n = atoms; if ((int)start.size() != 3 * n) fail("relax: the start positions are not 3 per atom");
        base = start; x0 = up(std::vector<float>(start.begin(), start.end()));
        x = alloc<float>(3 * n); f = alloc<float>(3 * n); xf = alloc<float>(4 * n); box = alloc<float>(4 * ((n + 31) / 32));
    }
    // the bonded terms, and the tiles (rows of 4 ints)
    void setTerms(const RxTermsArgs& t) {
        terms = t; terms.x0 = x0; terms.x = x; terms.f = f;
        const int total = t.np + t.nb + t.na + t.nt + t.ns + t.nc; termGroups = (total + 127) / 128;
        eTerms = alloc<float>((size_t)termGroups * 4); terms.energy = eTerms;
    }
    void setTiles(const std::vector<int>& tl) { ntiles = tl.size() / 4; tiles = up(tl); eTiles = alloc<float>(ntiles); }
    double start(int k) const { return (double)(float)base[k]; }   // (x0 as the device holds it)
    virtual const char* pairKernel() const = 0;
    virtual RxTilesArgs pairArgs() const = 0;
    // the energy and forces at x (f zeroed by the caller), in stream order
    void launchEval() {
        if (termGroups) mt::run("rx_terms", mt::Grid{(uint32_t)termGroups}, 128, terms);
        mt::run("rx_prep", mt::Grid{(uint32_t)((n + 127) / 128)}, 128, RxPrepArgs{x0, x, xf, box, (uint)n, 0});
        if (ntiles) { RxTilesArgs a = pairArgs(); a.tiles = tiles; a.xf = xf; a.x0 = x0; a.x = x; a.box = box; a.f = f; a.energy = eTiles; a.n = n; a.nt = ntiles;
                      mt::run(pairKernel(), mt::Grid{(uint32_t)((ntiles + 3) / 4)}, 128, a); }
    }
    // the energy of the last evaluation (after a sync): its partial sums added in double
    double energy() {
        double e = 0; const float* p = hostOf(eTerms); for (int k = 0; k < termGroups * 4; k++) e += p[k];
        const float* q = hostOf(eTiles); for (int k = 0; k < ntiles; k++) e += q[k];
        return e;
    }
    // the positions (host, 3n, nm) onto the device, and back
    void putX(const double* in) { mt::sync(); float* h = hostOf(x); for (int k = 0; k < 3 * n; k++) h[k] = (float)(in[k] - start(k)); }
    void getX(double* out) { mt::sync(); const float* h = hostOf(x); for (int k = 0; k < 3 * n; k++) out[k] = start(k) + h[k]; }
    // energy at in (host, 3n, nm); forces into force (host, 3n, kJ/mol/nm)
    double evaluate(const double* in, double* force) {
        putX(in); mt::fill(f, 0, (size_t)3 * n * 4); launchEval(); mt::sync();
        const float* h = hostOf(f); for (int k = 0; k < 3 * n; k++) force[k] = h[k];
        return energy();
    }
};

// A System on the device: energy and forces at any positions, the restraints (k to x0 on the restrained atoms) and
// the constraint springs (k, set per call) included. The start is x0.
struct DeviceSystem : MetalEval {
    float* qse = nullptr; u64* exm = nullptr; RxSpring* cons = nullptr; int ncons = 0;
    void setup(const System& S, const std::vector<char>& restrain, const std::vector<double>& x0in, double kRestraint) {
        init(S.n, x0in);
        std::vector<float> hq(4 * (size_t)n); for (int i = 0; i < n; i++) { hq[4 * i] = (float)(S.q[i] * std::sqrt(138.935456)); hq[4 * i + 1] = (float)(0.5 * S.sig[i]); hq[4 * i + 2] = (float)std::sqrt(4 * S.eps[i]); hq[4 * i + 3] = 0.f; }
        std::vector<u64> hm(2 * (size_t)n, 0); std::vector<RxPair> hp;
        // (the pairs among a disulfide's C-S-S-C, all exceptions, are skipped by a tag the four share: a prediction can put
        // them under 1 A apart, where the pair's rounding, left when it is taken out again, stops the line search)
        auto tag = [&](int i) -> float& { return hq[4 * i + 3]; };
        for (const Angle& a : S.angles) for (int end : {a.i, a.l})
            if (S.element[a.j] == "S" && S.element[end] == "S") tag(a.i) = tag(a.j) = tag(a.l) = 1.f + std::min(a.j, end);
        auto pairOf = [](int i, int j, double qq, double sig, double eps, float sign) { return RxPair{i, j, (float)(138.935456 * qq), (float)sig, (float)(4 * eps), sign}; };
        for (const Exception& e : S.exceptions) {
            const int lo = std::min(e.i, e.j), d = std::abs(e.i - e.j);
            if (d == 0) continue;
            if (d <= RX_EXW) { if (d <= 64) hm[2 * lo] |= 1ull << (d - 1); else hm[2 * lo + 1] |= 1ull << (d - 65); }
            else if (tag(e.i) == 0 || tag(e.i) != tag(e.j)) hp.push_back(pairOf(e.i, e.j, S.q[e.i] * S.q[e.j], 0.5 * (S.sig[e.i] + S.sig[e.j]), std::sqrt(S.eps[e.i] * S.eps[e.j]), -1.f));   // (out of the all-pairs sum)
            if (e.qq != 0 || e.eps != 0) hp.push_back(pairOf(e.i, e.j, e.qq, e.sig, e.eps, 1.f));
        }
        std::vector<RxSpring> hsp;
        for (int i = 0; i < n; i++) if (restrain[i]) hsp.push_back({i, -1, 0.f, (float)kRestraint, {(float)(start(3 * i) - x0in[3 * i]), (float)(start(3 * i + 1) - x0in[3 * i + 1]), (float)(start(3 * i + 2) - x0in[3 * i + 2])}});
        std::vector<RxSpring> hc; for (const Constraint& c : S.cons) hc.push_back({c.i, c.j, (float)c.d, 0.f, {0, 0, 0}});
        qse = up(hq); exm = up(hm); cons = up(hc); ncons = hc.size();
        setTiles(rxTileList(n));
        RxTermsArgs t{}; t.p = up(hp); t.b = up(rxBonds(S.bonds)); t.an = up(rxAngles(S.angles)); t.t = up(rxTorsions(S.torsions)); t.s = up(hsp); t.c = cons;
        t.np = hp.size(); t.nb = S.bonds.size(); t.na = S.angles.size(); t.nt = S.torsions.size(); t.ns = hsp.size(); t.nc = ncons;
        setTerms(t);
    }
    void setConstraintK(double k) { mt::sync(); RxSpring* h = hostOf(cons); for (int c = 0; c < ncons; c++) h[c].k = (float)k; }
    const uchar* mask() const { return nullptr; }   // (every atom moves)
    const char* pairKernel() const override { return "rx_tiles_amber"; }
    RxTilesArgs pairArgs() const override { RxTilesArgs a{}; a.qse = qse; a.exm = exm; return a; }
};

// Modeller's hydrogen force field (cleanup.h) on the device: 100 / (r / 0.1)^4 between every pair with a mobile atom
// within 1 nm, the H-parent bonds and the X-O-H angles. The start is x.
struct DeviceHydrogens : MetalEval {
    uchar* mobile = nullptr;
    void setup(const std::vector<char>& mob, const std::vector<Bond>& b, const std::vector<Angle>& an, const std::vector<double>& xin) {
        init(mob.size(), xin);
        mobile = up(std::vector<uchar>(mob.begin(), mob.end())); setTiles(rxTileList(n, &mob));
        RxTermsArgs t{}; t.b = up(rxBonds(b)); t.an = up(rxAngles(an)); t.nb = b.size(); t.na = an.size();
        setTerms(t);
    }
    const uchar* mask() const { return mobile; }   // (only the mobile atoms move)
    const char* pairKernel() const override { return "rx_tiles_hydrogen"; }
    RxTilesArgs pairArgs() const override { RxTilesArgs a{}; a.mobile = mobile; return a; }
};

// L-BFGS on E's energy from E.x (device) - x left there (the last accepted point; the previous on a failed line search,
// as liblbfgs reverts); only the atoms E.mask() names move (null: all). run() returns liblbfgs's status. The operations
// lbfgsRun asks for (lbfgs_run.h's Ops) are its members; the recursion's scalars on the host in double.
struct DeviceLbfgs {
    static constexpr int M = LBFGS_M, Q = 6 + 5 * (M - 1), P = 128;   // (relax.metal: 6 slots, 31 sums, out[q * 128 + group])
    static_assert(M == 6 && Q == 31, "relax.metal's update kernels are written for liblbfgs's m = 6");
    MetalEval& E; RxLbArgs A{}; float *out = nullptr, *outNext = nullptr;
    double sy[M * M] = {}, yy[M * M] = {}, ys[M] = {};   // (the Gram matrices s_i.y_j, y_i.y_j and y_i.s_i by slot)
    template <class Eval> explicit DeviceLbfgs(Eval& e) : DeviceLbfgs(e, e.mask()) {}
    DeviceLbfgs(MetalEval& e, const uchar* mask) : E(e) {
        const uint n3 = 3 * E.n;
        A.n3 = n3; A.groups = std::min<uint>(P, (n3 + 255) / 256);
        A.x0 = E.x0; A.x = E.x; A.f = E.f; A.mask = mask;
        A.g = E.alloc<float>(n3); A.xp = E.alloc<float>(n3); A.gp = E.alloc<float>(n3); A.d = E.alloc<float>(n3);
        A.S = E.alloc<float>((size_t)M * n3); A.Y = E.alloc<float>((size_t)M * n3);
        out = E.alloc<float>((size_t)Q * P); outNext = E.alloc<float>(P);
    }
    DeviceLbfgs(const DeviceLbfgs&) = delete; DeviceLbfgs& operator=(const DeviceLbfgs&) = delete;
    void lb(const char* kernel, const RxLbArgs& a) { mt::run(kernel, mt::Grid{a.groups}, 256, a); }
    double sum(const float* dev, int q) { const float* h = (const float*)mt::host(dev); double t = 0; for (uint b = 0; b < A.groups; b++) t += h[q * P + b]; return t; }
    // lbfgsRun's operations
    void trialKernels(double step) {   // x = xp + step d, the energy there, g and g.d
        RxLbArgs a = A; a.step = (float)step; a.out = out;
        lb("rx_lb_trial", a); E.launchEval(); lb("rx_lb_grad", a);
    }
    double trial(double step, double& dg) { trialKernels(step); mt::sync(); dg = sum(out, 0); return E.energy(); }
    double start(double& xnorm, double& gnorm) {   // (a trial of step 0 from xp = x, d = 0; then xp, gp and the norms)
        lb("rx_lb_begin", A);
        double dg; const double fx = trial(0.0, dg);
        RxLbArgs a = A; a.out = out; lb("rx_lb_start", a); mt::sync();
        xnorm = std::sqrt(std::max(0.0, sum(out, 0))); gnorm = std::sqrt(std::max(0.0, sum(out, 1)));
        return fx;
    }
    void steepest(double s) { RxLbArgs a = A; a.step = (float)s; lb("rx_lb_steepest", a); }
    // an iteration's update: s, y into slot `end`, the sums (pass 1); liblbfgs's two-loop recursion in its compact form on
    // the host (colabfold-cuda's lbUpdate, its scalar half); the direction and g.d (pass 2); then the first trial at step 1
    double updateTrial(int end, int bound, double& xnorm, double& gnorm, double& dginit, double& dg) {
        RxLbArgs a = A; a.e = end; a.bound = bound; a.out = out;
        lb("rx_lb_update1", a); mt::sync();
        double s[Q]; for (int q = 0; q < Q; q++) s[q] = sum(out, q);
        int slot[M]; for (int t = 0; t < M; t++) slot[t] = ((end - t) % M + M) % M;
        double SY[M][M], YY[M][M], sg[M], yg[M], yst[M], al[M], c[M];
        for (int t = 0; t < M; t++) for (int u = 0; u < M; u++) { const bool on = t < bound && u < bound; SY[t][u] = on ? sy[slot[t] * M + slot[u]] : 0; YY[t][u] = on ? yy[slot[t] * M + slot[u]] : 0; }
        yst[0] = s[2]; SY[0][0] = s[2]; YY[0][0] = s[3]; sg[0] = s[4]; yg[0] = s[5];
        for (int t = 1; t < M; t++) {
            const double* q = s + 6 + 5 * (t - 1); const bool on = t < bound;
            SY[0][t] = on ? q[0] : 0; SY[t][0] = on ? q[1] : 0; YY[0][t] = YY[t][0] = on ? q[2] : 0; sg[t] = on ? q[3] : 0; yg[t] = on ? q[4] : 0; yst[t] = on ? ys[slot[t]] : 1;
        }
        for (int t = 0; t < M; t++) { double v = -sg[t]; for (int u = 0; u < t; u++) v -= al[u] * SY[t][u]; al[t] = (t < bound && std::fabs(yst[t]) > 1e-30) ? v / yst[t] : 0; }
        const double gamma = s[3] > 1e-30 ? s[2] / s[3] : 1.0;
        for (int t = M - 1; t >= 0; t--) {
            double v = -yg[t]; for (int u = 0; u < M; u++) v -= al[u] * YY[t][u];
            v *= gamma; for (int u = t + 1; u < M; u++) v += c[u] * SY[u][t];
            c[t] = (t < bound && std::fabs(yst[t]) > 1e-30) ? al[t] - v / yst[t] : 0;
        }
        // (the newest pair's Gram entries and y.s, for later iterations)
        ys[end] = s[2]; sy[end * M + end] = s[2]; yy[end * M + end] = s[3];
        for (int t = 1; t < M; t++) if (t < bound) { const int u = slot[t]; sy[end * M + u] = SY[0][t]; sy[u * M + end] = SY[t][0]; yy[end * M + u] = yy[u * M + end] = YY[0][t]; }
        xnorm = std::sqrt(std::max(0.0, s[0])); gnorm = std::sqrt(std::max(0.0, s[1]));
        for (int t = 0; t < M; t++) { a.cs[t] = (float)c[t]; a.cy[t] = (float)(-gamma * al[t]); }
        a.gamma = (float)gamma; a.out = outNext;
        lb("rx_lb_update2", a);
        trialKernels(1.0); mt::sync();
        dginit = sum(outNext, 0); dg = sum(out, 0); return E.energy();
    }
    void revert() { lb("rx_lb_copy_back", A); mt::sync(); }   // (x, g back to the iteration's point)
    void idle() { mt::sync(); }
    int run(double epsilon, int maxIterations, int& evaluations) { return lbfgsRun(*this, epsilon, maxIterations, evaluations); }
};

// per residue, whether it clashes with another (violations.h): x [N][14][4] (x, y, z, radius; radius < 0 absent), A
inline std::vector<char> deviceClashes(int N, const std::vector<float>& hx, const std::vector<int>& hidx) {
    std::vector<char> hit(N, 0); if (N == 0) return hit;
    float* x = mt::uploadNew(hx.data(), hx.size()); int* idx = mt::uploadNew(hidx.data(), (size_t)N); uchar* h = mt::allocT<uchar>(N);
    mt::run("rx_clashes", mt::Grid{(uint32_t)((N + 127) / 128), (uint32_t)N}, 128, RxClashArgs{x, idx, h, (uint)N, 0});
    const std::vector<uchar> hh = mt::download(h, (size_t)N);
    for (int i = 0; i < N; i++) hit[i] = hh[i];
    mt::release(x); mt::release(idx); mt::release(h);
    return hit;
}

}  // namespace omm_relax
