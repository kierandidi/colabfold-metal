// AlphaFold 2's amber relax on the GPU (cpp/relax: the procedure; relax_backend.h: the host half) - colabfold-cuda's
// omm/relax kernels written for Metal, in float throughout as there:
//   - positions are displacements x from a start x0 fixed for the evaluator's life (both float): a difference of two
//     atoms is (x0_i - x0_j) + (x_i - x_j), so a step's rounding is the displacement's (~1e-8 nm), not the position's
//     (~5e-7 nm at 5 nm, which stalls the line search);
//   - every term, sum and force in float; forces added with float atomics, energies and dot products written as
//     partial sums (a simdgroup's or a threadgroup's) which the host adds in double.
// Nonbonded: every pair, no cutoff (amber99sb in vacuum, as AlphaFold's relax runs it), over 32 x 32 tiles, a
// simdgroup a row of them; a pair the exceptions replace is skipped by a mask over the 128 atoms after the lower one
// (one further is taken out by a bonded "pair" of sign -1; those within a disulfide's C-S-S-C by a shared tag).

#define RX_EXW 128u   // the exclusion mask's window: bit d - 1 for the pair (i, i + d), d = 1..128

struct RxPos {
  device const float* x0; device const float* x;
  float dif(int i, int j, int m) const { return (x0[3 * i + m] - x0[3 * j + m]) + (x[3 * i + m] - x[3 * j + m]); }
};
inline void rxAdd(device float* f, int k, float v) {
  atomic_fetch_add_explicit((device atomic_float*)(f + k), v, memory_order_relaxed);
}

// each block of 32 atoms relative to its first atom, and its box: centre and half extent (for a cutoff to skip a tile)
// - a simdgroup a block (128 threads a threadgroup: four blocks)
kernel void rx_prep(constant RxPrepArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
  const int i = (int)gid, o = i & ~31; const bool live = (uint)i < a.n;
  RxPos X{a.x0, a.x};
  float v[3] = {0, 0, 0};
  if (live) { for (int m = 0; m < 3; m++) v[m] = X.dif(i, o, m); for (int m = 0; m < 3; m++) a.xf[4 * i + m] = v[m]; a.xf[4 * i + 3] = 0; }
  float lo[3], hi[3];
  for (int m = 0; m < 3; m++) { lo[m] = simd_min(live ? v[m] : 0.f); hi[m] = simd_max(live ? v[m] : 0.f); }   // (atom o is 0: in)
  if (live && i == o) {
    device float* b = a.box + 4 * (i >> 5);
    for (int m = 0; m < 3; m++) b[m] = 0.5f * (lo[m] + hi[m]);
    b[3] = 0.5f * sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) + (hi[2] - lo[2]) * (hi[2] - lo[2]));
  }
}

// What a pair is: amber99sb's nonbonded (Coulomb and Lorentz-Berthelot Lennard-Jones, but an excluded pair) or Modeller's
// hydrogen term (100 / (r / 0.1)^4 within 1 nm, a pair with a mobile atom). Per atom: P::I (atom i's) and P::J (j's)
struct RxAmber {
  struct I { float4 p; ulong m0, m1; }; using J = float4;
  static float cutoff2() { return 0.f; }
  static I i(constant RxTilesArgs& a, int k) { return {((device const float4*)a.qse)[k], a.exm[2 * k], a.exm[2 * k + 1]}; }
  static J j(constant RxTilesArgs& a, int k) { return ((device const float4*)a.qse)[k]; }
  template <bool NEAR> static bool pair(thread const I& A, threadgroup const J& B, int i, int j, float r2, thread float& e, thread float& g) {
    const int d = j - i;
    if (A.p.w != 0 && A.p.w == B.w) return false;   // (within a disulfide's C-S-S-C)
    if (NEAR && d <= (int)RX_EXW) { const ulong w = d <= 64 ? A.m0 : A.m1; if ((w >> (ulong)((d - 1) & 63)) & 1ul) return false; }
    if (isnan(r2)) { e = NAN; g = NAN; return true; }
    if (r2 <= 1e-12f) { e = INFINITY; g = 0.f; return true; }
    const float ir = rsqrt(r2), ir2 = ir * ir, sg = A.p.y + B.y, ep4 = A.p.z * B.z, s2 = sg * sg * ir2, s6 = s2 * s2 * s2;
    const float qq = A.p.x * B.x * ir;
    e = fma(ep4, fma(s6, s6, -s6), qq); g = fma(6.f * ep4, s6 * fma(2.f, s6, -1.f), qq) * ir2;
    return true;
  }
};
struct RxHydrogen {
  struct I { uint m; }; struct J { uint m; };
  static float cutoff2() { return 1.f; }
  static I i(constant RxTilesArgs& a, int k) { return {(uint)a.mobile[k]}; }
  static J j(constant RxTilesArgs& a, int k) { return {(uint)a.mobile[k]}; }
  template <bool NEAR> static bool pair(thread const I& A, threadgroup const J& B, int, int, float r2, thread float& e, thread float& g) {
    if (!(A.m | B.m)) return false;
    if (isnan(r2)) { e = NAN; g = NAN; return true; }
    if (r2 >= 1.f) return false;
    if (r2 <= 1e-12f) { e = INFINITY; g = 0.f; return true; }
    const float ir2 = 1.f / r2; e = 0.01f * ir2 * ir2; g = 4.f * e * ir2; return true;
  }
};

// lane l holds atom i = I*32 + l and walks the J block's 32 (staged in threadgroup memory) in a rotated order, so each
// step every lane touches a different j: j's forces pass lane to lane with the walk and are added once a tile
template <class P, bool NEAR, bool FULL>
inline void rxTileLoop(thread const typename P::I& pi, float3 xo, threadgroup const float4* sx, threadgroup const typename P::J* sj,
                       int i, int jb, int n, bool diag, ushort l, thread float3& fi, thread float3& acc, thread float& e) {
  const bool live = i < n;
  for (int s = 0; s < 32; s++) {
    const int k = (l + s) & 31, j = jb + k;
    if (FULL || (live && j < n && (!diag || j > i))) {
      const float3 dv = xo - sx[k].xyz;
      float ee, g;
      if (P::template pair<NEAR>(pi, sj[k], i, j, dot(dv, dv), ee, g)) { e += ee; fi += g * dv; acc -= g * dv; }
    }
    acc = simd_shuffle(acc, (ushort)((l + 1) & 31));   // (the accumulator for j passes to the lane that takes it next)
  }
}
template <class P>
inline void rxTiles(constant RxTilesArgs& a, uint group, ushort w, ushort l, threadgroup float4 (*sx)[32], threadgroup typename P::J (*sj)[32]) {
  const int t = (int)group * 4 + w, n = (int)a.n;
  if (t >= (int)a.nt) return;   // (a whole simdgroup: nothing below synchronizes more than one)
  RxPos X{a.x0, a.x};
  const int I = a.tiles[4 * t], J0 = a.tiles[4 * t + 1], JN = a.tiles[4 * t + 2], i = I * 32 + l;
  float3 xi = 0; typename P::I pi{};
  if (i < n) { xi = ((device const float4*)a.xf)[i].xyz; pi = P::i(a, i); }
  float3 fi = 0; float e = 0;
  for (int Jt = J0; Jt < J0 + JN; Jt++) {
    const float3 o = float3(X.dif(I * 32, Jt * 32, 0), X.dif(I * 32, Jt * 32, 1), X.dif(I * 32, Jt * 32, 2));   // (the blocks' first atoms apart)
    if (P::cutoff2() > 0) {   // (boxes further apart than the cutoff and both radii: no pair counts - the same in every lane)
      const float4 A = ((device const float4*)a.box)[I], B = ((device const float4*)a.box)[Jt];
      const float3 c = o + A.xyz - B.xyz; const float reach = sqrt(P::cutoff2()) + A.w + B.w;
      if (dot(c, c) > reach * reach) continue;
    }
    const int jl = Jt * 32 + l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (jl < n) { sx[w][l] = ((device const float4*)a.xf)[jl]; sj[w][l] = P::j(a, jl); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float3 acc = 0; const float3 xo = xi + o;
    if ((Jt - I) * 32 <= (int)RX_EXW + 32) rxTileLoop<P, true, false>(pi, xo, sx[w], sj[w], i, Jt * 32, n, I == Jt, l, fi, acc, e);
    else if ((Jt + 1) * 32 <= n) rxTileLoop<P, false, true>(pi, xo, sx[w], sj[w], i, Jt * 32, n, false, l, fi, acc, e);   // (I < Jt: i real too)
    else rxTileLoop<P, false, false>(pi, xo, sx[w], sj[w], i, Jt * 32, n, false, l, fi, acc, e);
    if (jl < n) { rxAdd(a.f, 3 * jl, acc.x); rxAdd(a.f, 3 * jl + 1, acc.y); rxAdd(a.f, 3 * jl + 2, acc.z); }
  }
  if (i < n) { rxAdd(a.f, 3 * i, fi.x); rxAdd(a.f, 3 * i + 1, fi.y); rxAdd(a.f, 3 * i + 2, fi.z); }
  e = simd_sum(e);
  if (l == 0) a.energy[t] = e;
}
kernel void rx_tiles_amber(constant RxTilesArgs& a [[buffer(0)]], uint group [[threadgroup_position_in_grid]],
                           ushort w [[simdgroup_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]]) {
  threadgroup float4 sx[4][32]; threadgroup float4 sj[4][32];
  rxTiles<RxAmber>(a, group, w, l, sx, sj);
}
kernel void rx_tiles_hydrogen(constant RxTilesArgs& a [[buffer(0)]], uint group [[threadgroup_position_in_grid]],
                              ushort w [[simdgroup_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]]) {
  threadgroup float4 sx[4][32]; threadgroup RxHydrogen::J sj[4][32];
  rxTiles<RxHydrogen>(a, group, w, l, sx, sj);
}

// the bonded terms (colabfold-cuda's omm/relax/relax_gpu.cuh, term for term)
inline float rxTermPair(RxPair P, RxPos X, device float* f) {
  float d[3]; for (int m = 0; m < 3; m++) d[m] = X.dif(P.i, P.j, m);
  const float r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  if (isnan(r2)) {
    for (int m = 0; m < 3; m++) { rxAdd(f, 3 * P.i + m, NAN); rxAdd(f, 3 * P.j + m, NAN); }
    return NAN;
  }
  if (r2 <= 1e-12f) return 0.f;
  const float ir2 = 1.f / r2, ir = sqrt(ir2), s2 = P.sig * P.sig * ir2, s6 = s2 * s2 * s2;
  const float e = P.sign * (P.qq * ir + P.ep * (s6 * s6 - s6));
  const float g = P.sign * (P.qq * ir + 6.f * P.ep * (2.f * s6 * s6 - s6)) * ir2;
  for (int m = 0; m < 3; m++) { rxAdd(f, 3 * P.i + m, g * d[m]); rxAdd(f, 3 * P.j + m, -g * d[m]); }
  return e;
}
inline float rxTermBond(RxBond B, RxPos X, device float* f) {
  float d[3]; for (int m = 0; m < 3; m++) d[m] = X.dif(B.i, B.j, m);
  const float r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), dr = r - B.r0;
  const float g = isnan(r) ? NAN : (r > 1e-12f ? B.k * dr / r : 0.f);
  for (int m = 0; m < 3; m++) { rxAdd(f, 3 * B.i + m, -g * d[m]); rxAdd(f, 3 * B.j + m, g * d[m]); }
  return 0.5f * B.k * dr * dr;
}
inline float rxTermAngle(RxAngle A, RxPos X, device float* f) {
  float u[3], v[3]; for (int m = 0; m < 3; m++) { u[m] = X.dif(A.i, A.j, m); v[m] = X.dif(A.l, A.j, m); }
  const float ru = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]), rv = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (isnan(ru) || isnan(rv)) {
    for (int m = 0; m < 3; m++) { rxAdd(f, 3 * A.i + m, NAN); rxAdd(f, 3 * A.j + m, NAN); rxAdd(f, 3 * A.l + m, NAN); }
    return NAN;
  }
  if (ru <= 1e-12f || rv <= 1e-12f) return 0.f;
  float c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (ru * rv); c = max(-1.f, min(1.f, c));
  const float dth = acos(c) - A.th0, s = max(1e-12f, sqrt(1.f - c * c)), g = -A.k * dth / s;
  for (int m = 0; m < 3; m++) {
    const float dci = (v[m] / (ru * rv) - c * u[m] / (ru * ru)), dcl = (u[m] / (ru * rv) - c * v[m] / (rv * rv));
    rxAdd(f, 3 * A.i + m, -g * dci); rxAdd(f, 3 * A.l + m, -g * dcl); rxAdd(f, 3 * A.j + m, g * (dci + dcl));
  }
  return 0.5f * A.k * dth * dth;
}
inline float rxTermTorsion(RxTorsion T, RxPos X, device float* f) {
  float rij[3], rkj[3], rkl[3]; for (int q = 0; q < 3; q++) { rij[q] = X.dif(T.i, T.j, q); rkj[q] = X.dif(T.l, T.j, q); rkl[q] = X.dif(T.l, T.m, q); }
  const float mv[3] = {rij[1] * rkj[2] - rij[2] * rkj[1], rij[2] * rkj[0] - rij[0] * rkj[2], rij[0] * rkj[1] - rij[1] * rkj[0]};
  const float nv[3] = {rkj[1] * rkl[2] - rkj[2] * rkl[1], rkj[2] * rkl[0] - rkj[0] * rkl[2], rkj[0] * rkl[1] - rkj[1] * rkl[0]};
  const float m2 = mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2], n2 = nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2];
  const float rkjn = sqrt(rkj[0] * rkj[0] + rkj[1] * rkj[1] + rkj[2] * rkj[2]);
  if (isnan(rkjn) || isnan(m2) || isnan(n2)) {
    for (int q = 0; q < 3; q++) { rxAdd(f, 3 * T.i + q, NAN); rxAdd(f, 3 * T.j + q, NAN); rxAdd(f, 3 * T.l + q, NAN); rxAdd(f, 3 * T.m + q, NAN); }
    return NAN;
  }
  if (rkjn <= 1e-12f || m2 <= 1e-18f || n2 <= 1e-18f || m2 * n2 <= 1e-24f) return 0.f;
  float c = (mv[0] * nv[0] + mv[1] * nv[1] + mv[2] * nv[2]) / sqrt(m2 * n2); c = max(-1.f, min(1.f, c));
  const float phi = ((rij[0] * nv[0] + rij[1] * nv[1] + rij[2] * nv[2]) < 0 ? -1.f : 1.f) * acos(c);
  const float dV = -T.k * T.per * sin(T.per * phi - T.phase);
  const float p_ = (rij[0] * rkj[0] + rij[1] * rkj[1] + rij[2] * rkj[2]) / (rkjn * rkjn), q_ = (rkl[0] * rkj[0] + rkl[1] * rkj[1] + rkl[2] * rkj[2]) / (rkjn * rkjn);
  for (int q = 0; q < 3; q++) {
    const float fi = -dV * rkjn / m2 * mv[q], fl = dV * rkjn / n2 * nv[q];
    rxAdd(f, 3 * T.i + q, fi); rxAdd(f, 3 * T.m + q, fl);
    rxAdd(f, 3 * T.j + q, -fi + p_ * fi - q_ * fl); rxAdd(f, 3 * T.l + q, -fl - p_ * fi + q_ * fl);
  }
  return T.k * (1.f + cos(T.per * phi - T.phase));
}
inline float rxTermSpring(RxSpring S, RxPos X, device float* f) {
  if (S.j < 0) {
    float d[3]; for (int m = 0; m < 3; m++) d[m] = S.off[m] + X.x[3 * S.i + m];
    for (int m = 0; m < 3; m++) rxAdd(f, 3 * S.i + m, -S.k * d[m]);
    return 0.5f * S.k * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  }
  float d[3]; for (int m = 0; m < 3; m++) d[m] = X.dif(S.j, S.i, m);
  const float r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), dr = r - S.d;
  const float invr = isnan(r) ? NAN : (r > 1e-12f ? 1.f / r : 0.f);
  for (int m = 0; m < 3; m++) { rxAdd(f, 3 * S.i + m, S.k * dr * d[m] * invr); rxAdd(f, 3 * S.j + m, -S.k * dr * d[m] * invr); }
  return 0.5f * S.k * dr * dr;
}
kernel void rx_terms(constant RxTermsArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) {
  RxPos X{a.x0, a.x};
  int k = (int)gid; float e = 0;
  if (k < (int)a.np) e = rxTermPair(a.p[k], X, a.f); else { k -= a.np;
  if (k < (int)a.nb) e = rxTermBond(a.b[k], X, a.f); else { k -= a.nb;
  if (k < (int)a.na) e = rxTermAngle(a.an[k], X, a.f); else { k -= a.na;
  if (k < (int)a.nt) e = rxTermTorsion(a.t[k], X, a.f); else { k -= a.nt;
  if (k < (int)a.ns) e = rxTermSpring(a.s[k], X, a.f); else { k -= a.ns;
  if (k < (int)a.nc) e = rxTermSpring(a.c[k], X, a.f); } } } } }
  e = simd_sum(e);
  if (l == 0) a.energy[gid >> 5] = e;
}

// AlphaFold's clashes between residues i (the grid's y) and j > i by number: an atom pair closer than its radii's sum
// less 1.5 A, but the peptide bond C(i)-N(i+1) and slot 5 with slot 5 (CYS SG, masked for every residue as AlphaFold does)
kernel void rx_clashes(constant RxClashArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int i = (int)tg.y, j = (int)(tg.x * 128 + tid), N = (int)a.N;
  if (j >= N || !(a.index[i] < a.index[j])) return;
  const bool next = a.index[i] + 1 == a.index[j];
  device const float* A = a.x + (ulong)i * 56; device const float* B = a.x + (ulong)j * 56;
  for (int p = 0; p < 14; p++) { if (A[4 * p + 3] < 0) continue;
    for (int q = 0; q < 14; q++) { if (B[4 * q + 3] < 0) continue;
      if ((next && p == 2 && q == 0) || (p == 5 && q == 5)) continue;
      float s = 1e-10f; for (int m = 0; m < 3; m++) s += (A[4 * p + m] - B[4 * q + m]) * (A[4 * p + m] - B[4 * q + m]);
      if (sqrt(s) < A[4 * p + 3] + B[4 * q + 3] - 1.5f) { a.hit[i] = 1; a.hit[j] = 1; return; }
    } }
}

// ---------------------------------------------------------------- the L-BFGS vectors (lbfgs_run.h's operations)
// 256 threads a threadgroup, `groups` of them striding over the n3 floats; a kernel's N per-thread sums reduced to
// one per threadgroup, out[q * 128 + group]
#define RX_LB_FOR(k) for (uint k = group * 256 + tid; k < a.n3; k += a.groups * 256)
#define RX_MAX_WARPS 32u
template <int N> inline void rxPartials(thread const float (&v)[N], device float* out, uint group, uint tid, ushort w, ushort l, ushort nw,
                                        threadgroup float (*sh)[N]) {
  LF_UNROLL for (int q = 0; q < N; q++) { const float s = simd_sum(v[q]); if (l == 0 && w < RX_MAX_WARPS) sh[w][q] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < (uint)N) {
    const uint count = min((uint)nw, RX_MAX_WARPS);
    float t = 0; for (uint k = 0; k < count; k++) t += sh[k][tid];
    out[tid * 128 + group] = t;
  }
}
#define RX_LB_ARGS constant RxLbArgs& a [[buffer(0)]], uint group [[threadgroup_position_in_grid]], \
  uint tid [[thread_index_in_threadgroup]], ushort w [[simdgroup_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]], \
  ushort nw [[simdgroups_per_threadgroup]]
// a trial: x = xp + step d, the forces zeroed for the evaluation
kernel void rx_lb_trial(RX_LB_ARGS) { RX_LB_FOR(k) { a.x[k] = a.xp[k] + a.step * a.d[k]; a.f[k] = 0; } }
// its gradient (zero on an atom the mask holds fixed) and g.d
kernel void rx_lb_grad(RX_LB_ARGS) {
  threadgroup float sh[RX_MAX_WARPS][1]; float v[1] = {0};
  RX_LB_FOR(k) { const float gk = (!a.mask || a.mask[k / 3]) ? -a.f[k] : 0.f; a.g[k] = gk; v[0] += gk * a.d[k]; }
  rxPartials<1>(v, a.out, group, tid, w, l, nw, sh);
}
// the start: xp = x, gp = g, d = 0, and |x0 + x|^2, |g|^2
kernel void rx_lb_start(RX_LB_ARGS) {
  threadgroup float sh[RX_MAX_WARPS][2]; float v[2] = {0, 0};
  RX_LB_FOR(k) { a.xp[k] = a.x[k]; a.gp[k] = a.g[k]; const float p = a.x0[k] + a.x[k]; v[0] += p * p; v[1] += a.g[k] * a.g[k]; }
  rxPartials<2>(v, a.out, group, tid, w, l, nw, sh);
}
kernel void rx_lb_steepest(RX_LB_ARGS) { RX_LB_FOR(k) a.d[k] = -a.step * a.g[k]; }   // (d = -s g)
kernel void rx_lb_copy_back(RX_LB_ARGS) { RX_LB_FOR(k) { a.x[k] = a.xp[k]; a.g[k] = a.gp[k]; } }   // (revert)
kernel void rx_lb_begin(RX_LB_ARGS) { RX_LB_FOR(k) { a.xp[k] = a.x[k]; a.d[k] = 0; } }   // (start's step-0 trial: xp = x, d = 0)
// an iteration's update, pass 1 (colabfold-cuda's lbUpdate, its first pass): s = x - xp, y = g - gp into the newest slot e,
// xp = x, gp = g; the sums |x0 + x|^2, |g|^2, y.s, y.y, s.g, y.g, and with each older pair t < bound (slot (e - t) mod 6):
// s_e.y_t, s_t.y_e, y_e.y_t, s_t.g, y_t.g - 31 of them
kernel void rx_lb_update1(RX_LB_ARGS) {
  threadgroup float sh[RX_MAX_WARPS][31]; float acc[31];
  LF_UNROLL for (int q = 0; q < 31; q++) acc[q] = 0;
  device float* se = a.S + (ulong)a.e * a.n3; device float* ye = a.Y + (ulong)a.e * a.n3;
  RX_LB_FOR(k) {
    const float xk = a.x[k], gk = a.g[k], sk = xk - a.xp[k], yk = gk - a.gp[k], pk = a.x0[k] + xk;
    se[k] = sk; ye[k] = yk; a.xp[k] = xk; a.gp[k] = gk;
    acc[0] += pk * pk; acc[1] += gk * gk; acc[2] += yk * sk; acc[3] += yk * yk; acc[4] += sk * gk; acc[5] += yk * gk;
    LF_UNROLL for (uint t = 1; t < 6; t++) if (t < a.bound) {
      const uint slot = (a.e + 6 - t) % 6;
      const float su = a.S[(ulong)slot * a.n3 + k], yu = a.Y[(ulong)slot * a.n3 + k]; thread float* q = acc + 6 + 5 * (t - 1);
      q[0] += sk * yu; q[1] += su * yk; q[2] += yk * yu; q[3] += su * gk; q[4] += yu * gk;
    }
  }
  rxPartials<31>(acc, a.out, group, tid, w, l, nw, sh);
}
// pass 2, the recursion's coefficients from the host: d = -gamma g + sum_t (cs_t s_t + cy_t y_t), and g.d
kernel void rx_lb_update2(RX_LB_ARGS) {
  threadgroup float sh[RX_MAX_WARPS][1]; float v[1] = {0};
  RX_LB_FOR(k) {
    const float gk = a.g[k]; float dk = -a.gamma * gk;
    LF_UNROLL for (uint t = 0; t < 6; t++) if (t < a.bound) { const uint slot = (a.e + 6 - t) % 6; dk += a.cs[t] * a.S[(ulong)slot * a.n3 + k] + a.cy[t] * a.Y[(ulong)slot * a.n3 + k]; }
    a.d[k] = dk; v[0] += gk * dk;
  }
  rxPartials<1>(v, a.out, group, tid, w, l, nw, sh);
}
