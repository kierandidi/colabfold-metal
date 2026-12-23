// RFD4-Proteina's own kernels. Everything the trunk needs beyond core's GEMM, attention and LayerNorm: the
// RMSNorm this network uses throughout where AlphaFold's stacks use LayerNorm, the SwiGLU transition's middle, and
// the adaptive LayerNorm that conditions the pair track.
//
// 🔴 THE EPSILON IS INSIDE THE MEAN, NOT ON THE NORM: 1 / sqrt(mean(x^2) + eps), which is torch's RMSNorm and
// cpu/rfd4p/reference.js's `rmsNorm`. ef2's own RMS kernels use a different epsilon (1.19e-7, its network's)
// and are not interchangeable with these.

// a simdgroup a row, 8 rows a threadgroup
kernel void rfd4p_rms_norm(constant RfdRmsArgs& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                           uint3 ng [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const ulong row = (ulong)(tg.y * ng.x + tg.x) * 8 + sg;
  if (row >= a.rows) return;
  const int ldx = a.ldx ? a.ldx : a.C, ldy = a.ldy ? a.ldy : a.C;
  device const float* x = a.x ? a.x + row * ldx : nullptr;
  device const half* xh = a.xh ? a.xh + row * ldx : nullptr;
  float s = 0;
  for (int c = lane; c < a.C; c += 32) { const float v = x ? x[c] : (float)xh[c]; s += v * v; }
  const float inv = rsqrt(simd_sum(s) / (float)a.C + a.eps);
  for (int c = lane; c < a.C; c += 32) {
    const float v = (x ? x[c] : (float)xh[c]) * inv * (a.w ? a.w[c] : 1.f);
    if (a.y) a.y[row * ldy + c] = v;
    if (a.yh) a.yh[row * ldy + c] = (half)v;
  }
}

// a simdgroup a row: the RMS reciprocal alone, for a norm whose channel scale is folded into the next weight
kernel void rfd4p_rms_inv(constant RfdRmsInvArgs& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                          uint3 ng [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const ulong row = (ulong)(tg.y * ng.x + tg.x) * 8 + sg;
  if (row >= a.rows) return;
  device const float* x = a.x ? a.x + row * a.C : nullptr;
  device const half* xh = a.xh ? a.xh + row * a.C : nullptr;
  float s = 0;
  for (uint c = lane; c < a.C; c += 32) { const float v = x ? x[c] : (float)xh[c]; s += v * v; }
  const float inv = rsqrt(simd_sum(s) / (float)a.C + a.eps);
  if (lane == 0) a.inv[row] = inv;
}

// ...and that reciprocal applied down the [heads][rows] product's columns
kernel void rfd4p_bias_scale(LF_ARGS(RfdBiasScaleArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.rows * (ulong)a.heads) return;
  a.bias[t] = (half)((float)a.bias[t] * a.inv[t % a.rows]);
}

kernel void rfd4p_rms_norm2(constant RfdRms2Args& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                            uint3 ng [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const ulong slot = (ulong)(tg.y * ng.x + tg.x) * 8 + sg;
  if (slot >= a.rows * 2) return;
  const bool second = slot >= a.rows;
  const ulong row = second ? slot - a.rows : slot;
  device const half* x = a.xh + row * a.ld + (second ? a.off2 : 0);
  device half* y = a.yh + row * a.ld + (second ? a.off2 : 0);
  device const float* w = second ? a.w2 : a.w1;
  float s = 0;
  for (uint c = lane; c < a.C; c += 32) { const float v = (float)x[c]; s += v * v; }
  const float inv = rsqrt(simd_sum(s) / (float)a.C + a.eps);
  for (uint c = lane; c < a.C; c += 32) y[c] = (half)((float)x[c] * inv * w[c]);
}

kernel void rfd4p_swiglu(LF_ARGS(RfdSwigluArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.rows * (ulong)a.I) return;
  const ulong r = t / a.I, i = t - r * a.I;
  device const float* h = a.h + r * 2 * (ulong)a.I;
  const float v = lf_silu(h[a.I + i]) * h[i];
  if (a.g) a.g[t] = v;
  if (a.gh) a.gh[t] = (half)v;
}

// a simdgroup a row: Norm(x) * sigmoid(gamma) + beta, one conditioning row over every row (ln 0: RMSNorm, 1: LayerNorm)
kernel void rfd4p_adaln_bcast(constant RfdAdalnArgs& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                              uint3 ng [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const ulong row = (ulong)(tg.y * ng.x + tg.x) * 8 + sg;
  if (row >= a.rows) return;
  device const float* x = a.x + row * a.C;
  float mean = 0.f;
  if (a.ln != 0u) {
    float sm = 0;
    for (int c = lane; c < a.C; c += 32) sm += x[c];
    mean = simd_sum(sm) / (float)a.C;
  }
  float s = 0;
  for (int c = lane; c < a.C; c += 32) { const float v = x[c] - mean; s += v * v; }
  const float inv = rsqrt(simd_sum(s) / (float)a.C + a.eps);
  for (int c = lane; c < a.C; c += 32) {
    const float v = (x[c] - mean) * inv * lf_sigmoid(a.gamma[c]) + a.beta[c];
    if (a.y) a.y[row * a.C + c] = v;
    if (a.yh) a.yh[row * a.C + c] = (half)v;
  }
}

// a simdgroup a row: RMS(x) * sigmoid(gamma[row]) + beta[row]
kernel void rfd4p_adaln_rows(constant RfdAdalnRowsArgs& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                             uint3 ng [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const ulong row = (ulong)(tg.y * ng.x + tg.x) * 8 + sg;
  if (row >= a.rows) return;
  device const float* x = a.x + row * a.C;
  device const float* gm = a.gamma + row * (ulong)(a.ldg ? a.ldg : a.C);
  device const float* bt = a.beta + row * (ulong)(a.ldg ? a.ldg : a.C);
  float s = 0;
  for (int c = lane; c < a.C; c += 32) { const float v = x[c]; s += v * v; }
  const float inv = rsqrt(simd_sum(s) / (float)a.C + a.eps);
  for (int c = lane; c < a.C; c += 32) {
    const float v = x[c] * inv * lf_sigmoid(gm[c]) + bt[c];
    if (a.y) a.y[row * a.C + c] = v;
    if (a.yh) a.yh[row * a.C + c] = (half)v;
  }
}

kernel void rfd4p_scale_add(LF_ARGS(RfdScaleAddArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.rows * (ulong)a.C) return;
  a.x[t] += a.y[t] * lf_sigmoid(a.gamma[t]);
}

// 🔴 FLOAT32 AND ONE THREADGROUP A (QUERY, HEAD), WHICH IS A CORRECTNESS KERNEL AND NOT THE FAST ONE.
// core's `lf_attention` is the fast path - flash, half, its bias in log2 units - and this port will move
// onto it with the move MEASURED. Until then the trunk is held to a float64 reference at 1e-6, and a half
// attention cannot be: it would put the whole stack's bound at 1e-3 before any of it had been checked at all.
// Scores live in threadgroup memory, so n is bounded by it (the host refuses past LF_ATTN_MAX_N).
kernel void rfd4p_attention(constant RfdAttnArgs& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint3 tpg [[threads_per_threadgroup]],
                            threadgroup float* sc [[threadgroup(0)]]) {
  const uint i = tg.x, h = tg.y, n = a.n, D = a.dimHead, W = a.heads * D;
  device const float* qi = a.q + (ulong)i * W + h * D;
  // the scores, and their maximum
  float localMax = -INFINITY;
  for (uint j = tid; j < n; j += tpg.x) {
    device const float* kj = a.k + (ulong)j * W + h * D;
    float dot = 0, cc = 0;
    for (uint d = 0; d < D; ++d) { const float p = qi[d] * kj[d] - cc, t = dot + p; cc = (t - dot) - p; dot = t; }
    float s = dot * a.scale;
    if (a.bias) s += a.bias[((ulong)i * n + j) * a.heads + h];
    sc[j] = s;
    localMax = max(localMax, s);
  }
  threadgroup float red[32];
  const uint sgs = tpg.x / 32;
  if (tid % 32 == 0) red[tid / 32] = -INFINITY;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  localMax = simd_max(localMax);
  if (tid % 32 == 0) red[tid / 32] = localMax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = -INFINITY;
  for (uint s = 0; s < sgs; ++s) m = max(m, red[s]);
  // 🔴 AND A BARRIER BEFORE `red` IS WRITTEN AGAIN, WHICH IS THE ONE THAT WAS MISSING. The sum's reduction
  // reuses this array, so without it a fast simdgroup overwrote red[k] with its partial SUM while a slow one was
  // still reading red[k] for the MAX - a wrong maximum, a differently-scaled softmax, and a trajectory that came
  // out a few parts in a million out. It fired on about one step in fifty: a single trunk pass was deterministic
  // over twelve runs and a two-step trajectory over eight, while sixty steps gave four different designs in six
  // runs. A difference between runs is a race, and a race in a reduction is a missing barrier.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // exp and its sum
  float localSum = 0, cs = 0;
  for (uint j = tid; j < n; j += tpg.x) {
    const float e = exp(sc[j] - m);
    sc[j] = e;
    const float p = e - cs, t = localSum + p;
    cs = (t - localSum) - p;
    localSum = t;
  }
  localSum = simd_sum(localSum);
  if (tid % 32 == 0) red[tid / 32] = localSum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0;
  for (uint s = 0; s < sgs; ++s) sum += red[s];
  const float invSum = sum > 0 ? 1.f / sum : 0.f;
  // the context, a thread a channel of this head
  device const float* v0 = a.v + a.vOff + h * D;
  for (uint d = tid; d < D; d += tpg.x) {
    float acc = 0, ca = 0;
    for (uint j = 0; j < n; ++j) {
      const float p = sc[j] * invSum * v0[(ulong)j * a.ldv + d] - ca, t = acc + p;
      ca = (t - acc) - p;
      acc = t;
    }
    const ulong at = (ulong)i * W + h * D + d;
    const float v = lf_sigmoid(a.g[at]) * acc;
    if (a.out) a.out[at] = v;
    if (a.outH) a.outH[at] = (half)v;
  }
}

// 🔴 A THREADGROUP A PAIR ROW, NOT A THREAD AN ELEMENT, because the row index cost more than the arithmetic.
// Apple's GPUs have no integer divider, so `row = t / P` is a software routine - and run once per ELEMENT that
// was 12.9 million of them a call, which held this kernel at 33 GB/s where the band next to it reaches 127. The
// row comes from the threadgroup's own index now and the channel from the thread's: no division at all.
kernel void rfd4p_pair_write(constant RfdPairWriteArgs& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                             uint3 ng [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint3 tpg [[threads_per_threadgroup]]) {
  const ulong row = (ulong)tg.y * ng.x + tg.x;
  if (row >= a.rows) return;
  const uint P = a.P;
  const ulong i = row / a.n, j = row - i * a.n;
  device const float* pi = a.pij + j * 2 * (ulong)P;
  device const float* pj = a.pij + i * 2 * (ulong)P + P;
  device const float* pair = a.pair + row * P;
  device float* z = a.z + row * P;
  if (a.mode == 0u) {
    for (uint c = tid; c < P; c += tpg.x) z[c] = pair[c] + pi[c] * pj[c];
  } else {
    for (uint c = tid; c < P; c += tpg.x) z[c] = pair[c] + pi[c] + pj[c];
  }
}

// a thread a (pair row, channel): the gate applied and the value transposed into its channel's plane
kernel void rfd4p_tri_ab(LF_ARGS(RfdTriAbArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.rows * (ulong)a.T) return;
  const ulong row = t / a.T, c = t - row * a.T;
  const ulong at = c * a.rows + row;
  const float ga = a.gate != 0u ? lf_silu(a.aG[t]) : lf_sigmoid(a.aG[t]);
  const float gb = a.gate != 0u ? lf_silu(a.bG[t]) : lf_sigmoid(a.bG[t]);
  a.aT[at] = a.aP[t] * ga;
  a.bT[at] = a.bP[t] * gb;
}

kernel void rfd4p_tri_gather(LF_ARGS(RfdTriGatherArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.rows * (ulong)a.T) return;
  const ulong row = t / a.T, c = t - row * a.T;
  a.out[t] = a.x[c * a.rows + row];
}

kernel void rfd4p_mul_sigmoid(LF_ARGS(RfdMulSigmoidArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.n) return;
  const float gv = a.gate != 0u ? lf_silu(a.g[t]) : lf_sigmoid(a.g[t]);
  a.y[t] += a.x[t] * gv;
}

kernel void rfd4p_mul_sigmoid_h(LF_ARGS(RfdMulSigmoidHArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.n) return;
  const float g = (float)a.g[t];
  a.y[t] += (float)a.x[t] * (a.gate != 0u ? lf_silu(g) : lf_sigmoid(g));
}

kernel void rfd4p_mul_sigmoid_hh(LF_ARGS(RfdMulSigmoidHHArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.n) return;
  const float g = (float)a.g[t];
  a.y[t] = (half)((float)a.y[t] + (float)a.x[t] * (a.gate != 0u ? lf_silu(g) : lf_sigmoid(g)));
}

// a simdgroup a row: LayerNorm(x) * sigmoid(gamma[row]) + beta[row] - the x-norm inside `adaptiveLayerNorm` has
// neither scale nor offset of its own, so this is (x - mean) / sqrt(var + eps) and then the conditioning
kernel void rfd4p_adaln_rows_ln(constant RfdAdalnRowsLnArgs& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                                uint3 ng [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  const ulong row = (ulong)(tg.y * ng.x + tg.x) * 8 + sg;
  if (row >= a.rows) return;
  device const float* x = a.x + row * a.C;
  device const float* gm = a.gamma + row * (ulong)(a.ldg ? a.ldg : a.C);
  device const float* bt = a.beta + row * (ulong)(a.ldg ? a.ldg : a.C);
  float sum = 0;
  for (int c = lane; c < a.C; c += 32) sum += x[c];
  const float mean = simd_sum(sum) / (float)a.C;
  float var = 0;
  for (int c = lane; c < a.C; c += 32) { const float d = x[c] - mean; var += d * d; }
  const float inv = rsqrt(simd_sum(var) / (float)a.C + a.eps);
  for (int c = lane; c < a.C; c += 32) {
    const float v = (x[c] - mean) * inv * lf_sigmoid(gm[c]) + bt[c];
    if (a.y) a.y[row * a.C + c] = v;
    if (a.yh) a.yh[row * a.C + c] = (half)v;
  }
}

kernel void rfd4p_gather_rows(LF_ARGS(RfdRowsArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.rows * (ulong)a.C) return;
  const ulong r = t / a.C, c = t - r * a.C;
  a.out[t] = a.in[(ulong)a.idx[r] * a.C + c];
}

kernel void rfd4p_scatter_rows(LF_ARGS(RfdRowsArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.rows * (ulong)a.C) return;
  const ulong r = t / a.C, c = t - r * a.C;
  a.out[(ulong)a.idx[r] * a.C + c] = a.in[t];
}

// a thread a pair row: the previous step's one-hot cleared and this step's written
kernel void rfd4p_pair_dists(LF_ARGS(RfdPairDistArgs)) {
  const ulong r = LF_INDEX;
  if (r >= a.rows) return;
  const uint i = lf_udiv((uint)r, a.n), j = (uint)r - i * a.n;
  const float dx = a.caNm[i * 3] - a.caNm[j * 3];
  const float dy = a.caNm[i * 3 + 1] - a.caNm[j * 3 + 1];
  const float dz = a.caNm[i * 3 + 2] - a.caNm[j * 3 + 2];
  const float d = sqrt(dx * dx + dy * dy + dz * dz);
  // bucketize(right=false): the first limit NOT below d
  const uint limits = a.dim > 0u ? a.dim - 1u : 0u;
  uint bin = 0;
  if (a.dim == 2u) {
    bin = a.dmin < d ? 1u : 0u;
  } else if (a.dim > 2u) {
    const float step = (a.dmax - a.dmin) / (float)(a.dim - 2u);
    while (bin < limits && a.dmin + step * (float)bin < d) bin += 1u;
  }
  device float* row = a.pair + r * a.stride + a.off;
  for (uint k = 0; k < a.dim; ++k) row[k] = k == bin ? 1.f : 0.f;
}

kernel void rfd4p_sim_step(LF_ARGS(RfdStepArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.n) return;
  const ulong token = t / a.dim;
  const float live = a.emit[token] != 0.f ? 1.f : 0.f;
  const float x = a.x[t], raw = a.v[t];
  const float v = a.param != 0u ? (raw - x) / (1.f - a.t + 1e-5f) : raw;
  a.x1[t] = live != 0.f ? (a.param != 0u ? raw : x + (1.f - a.t) * v) : 0.f;
  // `vf_tsr` at t = 0 leaves x where it is (the rescaled velocity is zero there)
  if (a.mode == 0u && a.t == 0.f) { if (live == 0.f) a.x[t] = 0.f; return; }
  float delta;
  if (a.mode == 1u || (a.mode == 2u && !a.stochastic)) {
    delta = v * a.dt;
  } else if (a.mode == 0u && !a.stochastic) {
    const float vs = x * a.vsCoef + a.r * v;
    delta = vs * a.dt;
  } else {
    const float score = (a.t * v - x) / max(1.f - a.t, 1e-12f);
    if (a.mode == 2u) {
      delta = (v + a.gt * score) * a.dt + a.std * a.eps[t];
    } else {
      const float ss = score * a.r;
      // 🔴 NOT `(x + (1 - t) ss) / t`, WHICH IS THE SAME NUMBER AND LOSES IT. At the first step t is 1e-3 and
      // r is 1 to six figures, so `x + (1 - t) score r` subtracts two nearly equal quantities and then
      // multiplies the remainder by 1000: in float32 the answer is rounding. The identity
      //   (x + (1 - t) r (t v - x) / (1 - t)) / t = x (1 - r) / t + r v
      // has no cancellation in it, and (1 - r) / t comes from the tsr ratio's closed form on the host, where
      // 1 - r = A (1 - k) / k / (A / k + 1) with A = snr sigma^2 - exact for small A rather than 1 minus 1.
      // Measured: the backbone's first step went 4.1e-4 against the reference to 5.7e-7.
      const float vs = x * a.vsCoef + a.r * v;
      delta = (vs + a.gt * ss) * a.dt + a.std * a.eps[t];
    }
  }
  a.x[t] = live != 0.f ? x + delta : 0.f;
}

// a threadgroup a channel: the channel's mean over the emitted tokens, subtracted. One group touches one channel
// and nothing else, so the reduction needs no cross-group communication.
kernel void rfd4p_center(constant RfdCenterArgs& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint3 tpg [[threads_per_threadgroup]]) {
  const uint c = tg.x;
  if (c >= a.dim) return;
  threadgroup float red[32];
  threadgroup float cnt[32];
  float sum = 0, count = 0;
  for (ulong t = tid; t < a.tokens; t += tpg.x) {
    if (a.emit[t] == 0.f) continue;
    sum += a.x[t * a.dim + c];
    count += 1.f;
  }
  sum = simd_sum(sum);
  count = simd_sum(count);
  const uint sgs = min(max(1u, (tpg.x + 31u) / 32u), 32u);
  if (tid % 32 == 0 && (tid / 32) < sgs) { red[tid / 32] = sum; cnt[tid / 32] = count; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0, n = 0;
  for (uint s = 0; s < sgs; ++s) { total += red[s]; n += cnt[s]; }
  const float mean = total / max(n, 1.f);
  for (ulong t = tid; t < a.tokens; t += tpg.x)
    a.x[t * a.dim + c] = a.emit[t] != 0.f ? a.x[t * a.dim + c] - mean : 0.f;
}

// the gate over CHANNEL-MAJOR planes: a thread's reads and its write are one index, so everything coalesces
kernel void rfd4p_tri_ab_hm(LF_ARGS(RfdTriAbHArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.rows * (ulong)a.T) return;
  a.aT[t] = (half)((float)a.aP[t] * lf_sigmoid((float)a.aG[t]));
  a.bT[t] = (half)((float)a.bP[t] * lf_sigmoid((float)a.bG[t]));
}

// the same gate with optional biases and/or SiLU gate, as a SEPARATE kernel so the common path pays nothing
kernel void rfd4p_tri_ab_hmb(LF_ARGS(RfdTriAbHArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.rows * (ulong)a.T) return;
  const ulong c = t / a.rows;        // channel-major: the plane this element is in
  const float ap = (float)a.aP[t] + (a.baP ? a.baP[c] : 0.f);
  const float ag = (float)a.aG[t] + (a.baG ? a.baG[c] : 0.f);
  const float bp = (float)a.bP[t] + (a.bbP ? a.bbP[c] : 0.f);
  const float bg = (float)a.bG[t] + (a.bbG ? a.bbG[c] : 0.f);
  a.aT[t] = (half)(ap * (a.gate != 0u ? lf_silu(ag) : lf_sigmoid(ag)));
  a.bT[t] = (half)(bp * (a.gate != 0u ? lf_silu(bg) : lf_sigmoid(bg)));
}

kernel void rfd4p_swiglu_h(LF_ARGS(RfdSwigluHArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.rows * (ulong)a.I) return;
  const ulong r = t / a.I, i = t - r * a.I;
  device const half* h = a.h + r * 2 * (ulong)a.I;
  a.g[t] = (half)(lf_silu((float)h[a.I + i]) * (float)h[i]);
}

// the hadamard / outer-sum pair write over a half track (see rfd4p_pair_write for why the row is the threadgroup's)
kernel void rfd4p_pair_write_h(constant RfdPairWriteHArgs& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                               uint3 ng [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint3 tpg [[threads_per_threadgroup]]) {
  const ulong row = (ulong)tg.y * ng.x + tg.x;
  if (row >= a.rows) return;
  const uint P = a.P;
  const ulong i = row / a.n, j = row - i * a.n;
  device const float* pi = a.pij + j * 2 * (ulong)P;
  device const float* pj = a.pij + i * 2 * (ulong)P + P;
  device const half* pair = a.pair + row * P;
  device half* z = a.z + row * P;
  if (a.mode == 0u) {
    for (uint c = tid; c < P; c += tpg.x) z[c] = (half)((float)pair[c] + pi[c] * pj[c]);
  } else {
    for (uint c = tid; c < P; c += tpg.x) z[c] = (half)((float)pair[c] + pi[c] + pj[c]);
  }
}

kernel void rfd4p_add_h(LF_ARGS(RfdAddHArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.n) return;
  a.y[t] = (half)((float)a.a[t] + (float)a.b[t]);
}

kernel void rfd4p_transpose_h(LF_ARGS(RfdTransposeHArgs)) {
  const ulong t = LF_INDEX;
  if (t >= a.rows * (ulong)a.cols) return;
  const ulong r = t / a.cols, c = t - r * a.cols;
  a.out[c * a.rows + r] = a.in[t];
}
