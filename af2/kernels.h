// AlphaFold 2's kernel arguments (core/args.h conventions: one declaration for the host and the kernels)
#pragma once
#include "args.h"

// ---------------------------------------------------------------- the embedder
struct TargetFeatArgs { CP(int) aatype; DP(half) tf; uint L, pad; };
struct BroadcastRowsArgs { DP(float) msa; CP(float) row; u64 rows; uint L, C; };
struct OuterSumArgs { DP(float) pair; CP(float) left; CP(float) right; uint L, C; uint add, pad; };   // add: pair += rather than =
struct PrevDgramArgs { CP(float) pos37; CP(int) aatype; DP(half) out; uint L, pad; };
struct RelposArgs { CP(int) ri; CP(int) asym; CP(int) entity; CP(int) sym; DP(half) out; uint L, chainRows; };
struct ExtraFeatArgs { CP(int) codes; CP(float) hasDel; CP(float) delVal; DP(half) out; u64 rows; };
struct PairMaskArgs { CP(float) seqMask; DP(float) out; uint L, pad; };

// ---------------------------------------------------------------- the Evoformer
// a [pairs][H] projection (+ 1e9 (mask - 1)) -> the attention's bias [H][L][L] in log2 units; transposed: b[h][q][k]
// = proj[k][q] (the ending node)
struct BiasLayoutArgs { CP(float) proj; CP(float) pairMask; DP(half) out; uint L, H, transposed, stride; };
struct PairBiasArgs { CP(half) pn; CP(half) W; CP(float) pairMask; DP(half) out; uint L, C, H, transposed, stride, pad; };
// the triangle's projection and gate (AF2's halves: a's C columns, then b's) as gemmTriGate's weight and bias
struct TriGateW2Args { CP(half) proj; CP(half) gate; CP(float) pb; CP(float) gb; DP(half) w4; DP(float) b4; uint C, B, quarters, pad; };
struct QkvgWArgs { CP(half) q; CP(half) k; CP(half) v; CP(half) g; CP(float) gb; DP(half) out; DP(float) b; uint C, W, B, pad; };
struct ScaleRowsHArgs { DP(half) x; DP(half) y; CP(float) mask; u64 rows; uint C, pad; };
struct OpmPermuteArgs { CP(half) Pm; DP(half) X; uint bi, L, O, pad; };
struct OpmAddArgs { DP(float) pair; CP(float) Y; CP(float) bias; CP(float) norm; DP(half) lnOut; CP(float) lnScale; CP(float) lnOffset; u64 i0; uint bi, L, C, pad; };
struct OpmAddHArgs { DP(half) pair; CP(float) Y; CP(float) bias; CP(float) norm; DP(half) lnOut; CP(float) lnScale; CP(float) lnOffset; u64 i0; uint bi, L, C, pad; };
struct OpmLeftArgs { CP(half) lt; DP(half) out; uint S, L, O; float scale; uint ld; CP(float) bias; DP(float) bt; };
struct MaskNormArgs { CP(float) mask; DP(float) norm; uint S, L; };
struct GlobalAttnArgs { CP(half) xn; CP(float) kv; CP(float) mask; CP(half) qw; DP(float) avg; uint S, L, C, H, D, pad; };
struct GlobalGateArgs { CP(float) avg; CP(float) gate; DP(half) out; uint S, L, W, pad; };
struct VgGateArgs { CP(half) vg; DP(half) out; uint rows, W; };
// --use-dropout (main.mm): a stack's keep masks for one pass, `count` blocks of `stride` bytes (cuda/af2 dropout.cuh's
// drawK), and a residual += its retained update, rescaled (addK there)
struct DropDrawArgs { DP(uchar) masks; uint seed, pass, stack, L, pairC, stride, count, pad; };
struct DropAddArgs { DP(float) x; CP(float) u; CP(uchar) keep; u64 n; uint LC, C, ending; float scale; };
struct DropAddHArgs { DP(half) x; CP(half) u; CP(uchar) keep; u64 n; uint LC, C, ending; float scale; };

// ---------------------------------------------------------------- templates
struct TmplPairArgs { CP(int) aatype; CP(float) pos; CP(float) mask; CP(int) asym; CP(float) w0; CP(float) w1; CP(float) w2; CP(float) w3;
                      CP(float) w4; CP(float) w5; CP(float) w6; CP(float) w7; CP(float) bsum; DP(float) act; uint L, C; };
struct TmplPairMonoArgs { CP(int) aatype; CP(float) pos; CP(float) mask; CP(float) w; CP(float) b; DP(float) act; uint L, C; };
struct ReluScaleArgs { CP(float) x; DP(half) y; u64 n; float s; uint pad; };
struct PointAttnArgs { CP(float) q; CP(float) k; CP(float) v; DP(float) out; u64 pairs; uint T, H, D, pad; };
struct TorsionFeatArgs { CP(int) aatype; CP(float) pos; CP(float) mask; DP(half) feat; DP(float) rowMask; uint L, pad; };

// ---------------------------------------------------------------- the structure module and the heads
struct IdentityRigidArgs { DP(float) r; uint L, pad; };
struct PointsGlobalArgs { CP(float) proj; CP(float) rig; DP(float) qp; DP(float) kp; DP(float) vp; uint L, H, Pq, Pv, ldp, pad; };
struct IpaWeightsArgs { CP(float) qs; CP(float) ks; CP(float) qp; CP(float) kp; CP(float) b2d; CP(float) pw; CP(float) seqMask;
                        DP(float) attn; uint L, H, Cs, Pq, lds; float qScale; };
struct IpaOutputsArgs { CP(float) attn; CP(float) vs; CP(float) vp; CP(float) act2d; CP(float) rig; DP(half) fin;
                        uint L, H, Cs, Pv, C2, ldv; };
struct RigidUpdateArgs { DP(float) rig; CP(float) upd; uint L, pad; };
struct ReluCopyArgs { CP(float) x; DP(float) y; DP(half) yh; u64 n; };
struct SoftplusArgs { CP(float) raw; DP(float) out; uint H; float base; };
struct SidechainArgs { CP(float) unnorm; CP(float) rig; CP(int) aatype; CP(float) defaultFrames; CP(int) atom14Group;
                       CP(float) litPos; CP(float) atom14Mask; CP(int) atom37To14; CP(float) atom37Mask; CP(float) seqMask;
                       DP(float) angles; DP(float) pos14; DP(float) pos37; uint L; float positionScale; };
struct PaeTmArgs { CP(float) logits; DP(float) pae; DP(float) tm; u64 pairs; float d0; uint pad; };
struct SymmetriseArgs { CP(float) x; DP(float) y; uint L, C; };
struct Contact8Args { CP(float) logits; DP(float) out; u64 pairs; };

// ---------------------------------------------------------------- the relax (relax.metal, relax_backend.h)
// AlphaFold 2's amber relax (cpp/relax) in float: positions as displacements x from a start x0, both [n][3] nm.
// The terms as the device holds them; a pair's sign +1 adds it, -1 takes it out (an excluded pair the mask missed);
// a spring to a point (j < 0) holds off = x0_i - p, so x_i - p = off + x_i's displacement
struct RxPair { int i, j; float qq, sig, ep, sign; };          // qq: 138.935456 q_i q_j; ep: 4 epsilon
struct RxBond { int i, j; float r0, k; };
struct RxAngle { int i, j, l; float th0, k; };
struct RxTorsion { int i, j, l, m; float per, phase, k; };
struct RxSpring { int i, j; float d, k; float off[3]; };
// each 32-atom block's atoms relative to its first (xf [n][4]) and its box (centre, half extent: box [blocks][4])
struct RxPrepArgs { CP(float) x0; CP(float) x; DP(float) xf; DP(float) box; uint n, pad; };
// the tiles of 32 x 32 atoms, a simdgroup a row of them (tiles [nt][4]: I, the first J, how many); amber: qse [n][4]
// (q sqrt(138.935456), sigma / 2, sqrt(4 epsilon), the disulfide tag) and the exclusion masks exm [n][2]; hydrogens:
// mobile [n] (the 1/r^4 term within 1 nm). Forces added into f atomically, each row's energy into energy[row]
struct RxTilesArgs { CP(int) tiles; CP(float) xf; CP(float) x0; CP(float) x; CP(float) box; CP(float) qse; CP(u64) exm;
                     CP(uchar) mobile; DP(float) f; DP(float) energy; uint n, nt; };
// every bonded term, a thread a term in this order; each simdgroup's energy into energy[thread / 32]
struct RxTermsArgs { CP(RxPair) p; CP(RxBond) b; CP(RxAngle) an; CP(RxTorsion) t; CP(RxSpring) s; CP(RxSpring) c;
                     CP(float) x0; CP(float) x; DP(float) f; DP(float) energy; uint np, nb, na, nt, ns, nc; };
// AlphaFold's clash check: residues i (the grid's y) and j, x [N][14][4] (x, y, z, radius; radius < 0 absent), A
struct RxClashArgs { CP(float) x; CP(int) index; DP(uchar) hit; uint N, pad; };
// the L-BFGS vectors (n3 = 3n floats each; S, Y [m][n3]); a kernel's per-threadgroup partial sums into
// out[q * 128 + group], summed on the host in double. mask (per atom, may be null): only those atoms move
struct RxLbArgs { CP(float) x0; DP(float) x; DP(float) g; DP(float) xp; DP(float) gp; DP(float) d; DP(float) S; DP(float) Y;
                  DP(float) f; CP(uchar) mask; DP(float) out; uint n3, groups; float step; uint e, bound, pad;
                  float cs[6], cy[6], gamma, pad2; };
