// Host unit tests for RFD4-Proteina input validation and RAII buffer cleanup.
// Build and run under Linux ASan + UBSan:
//   setarch x86_64 -R g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -I rfd4p tests/rfd4p_input_validation_test.cpp -o /tmp/opencode/rfd4p_input_validation_test && /tmp/opencode/rfd4p_input_validation_test
#include "validation.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

void expect(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    ++g_failed;
  }
}

#define CHECK(expr) expect((expr), #expr, __LINE__)

void testCheckedArithmeticAndTensorLen() {
  size_t out = 0;
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  CHECK(rfd4p_val::checkedMul(0, kMax, out) && out == 0);
  CHECK(rfd4p_val::checkedMul(kMax, 1, out) && out == kMax);
  CHECK(!rfd4p_val::checkedMul(kMax / 2 + 1, 2, out));
  CHECK(rfd4p_val::checkedAdd(kMax - 5, 5, out) && out == kMax);
  CHECK(!rfd4p_val::checkedAdd(kMax - 5, 6, out));

  CHECK(rfd4p_val::checkTensorLen(true, 42, 42));
  CHECK(!rfd4p_val::checkTensorLen(false, 42, 42));
  CHECK(!rfd4p_val::checkTensorLen(true, 41, 42));
  CHECK(!rfd4p_val::checkTensorLen(true, 43, 42));
}

void testDistSpan() {
  constexpr int kIntMax = std::numeric_limits<int>::max();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  CHECK(rfd4p_val::validDistSpan(128, 0, 30, 0.1, 3.0));
  CHECK(rfd4p_val::validDistSpan(3, 0, 3, 1.0, 1.0));
  CHECK(rfd4p_val::validDistSpan(32, 29, 3, -2.0, 2.0));

  CHECK(!rfd4p_val::validDistSpan(0, 0, 3, 0.1, 3.0));
  CHECK(!rfd4p_val::validDistSpan(128, -1, 30, 0.1, 3.0));
  CHECK(!rfd4p_val::validDistSpan(128, 0, 2, 0.1, 3.0));
  CHECK(!rfd4p_val::validDistSpan(128, 0, 0, 0.1, 3.0));
  CHECK(!rfd4p_val::validDistSpan(128, 0, -5, 0.1, 3.0));
  CHECK(!rfd4p_val::validDistSpan(128, 99, 30, 0.1, 3.0));
  CHECK(!rfd4p_val::validDistSpan(128, kIntMax, 3, 0.1, 3.0));
  CHECK(!rfd4p_val::validDistSpan(128, 10, kIntMax, 0.1, 3.0));
  CHECK(!rfd4p_val::validDistSpan(128, 0, 30, 3.1, 3.0));
  CHECK(!rfd4p_val::validDistSpan(128, 0, 30, nan, 3.0));
  CHECK(!rfd4p_val::validDistSpan(128, 0, 30, 0.1, nan));
  CHECK(!rfd4p_val::validDistSpan(128, 0, 30, -inf, 3.0));
  CHECK(!rfd4p_val::validDistSpan(128, 0, 30, 0.1, inf));
  CHECK(!rfd4p_val::validDistSpan(128, 0, 30, -3e38, 3e38));
  CHECK(!rfd4p_val::validDistSpan(128, 0, 30, 0.0, 1e300));
  CHECK(!rfd4p_val::validDistSpan(128, 0, 30, -1e300, 0.0));
}

void testChiralSpanAndInputs() {
  CHECK(rfd4p_val::validChiralSpan(100, 0, 8, 4));
  CHECK(rfd4p_val::validChiralSpan(18, 0, 3, 1));
  CHECK(rfd4p_val::validChiralSpan(50, 32, 8, 4));

  CHECK(!rfd4p_val::validChiralSpan(17, 0, 8, 4));
  CHECK(!rfd4p_val::validChiralSpan(50, -1, 8, 4));
  CHECK(!rfd4p_val::validChiralSpan(50, 33, 8, 4));
  CHECK(!rfd4p_val::validChiralSpan(50, 0, 2, 4));
  CHECK(!rfd4p_val::validChiralSpan(50, 0, 8, 0));
  CHECK(!rfd4p_val::validChiralSpan(50, 0, 8, -3));

  const int n = 3;
  const int fw = 5;  // o0, o1, and 3 neighbour slots
  std::vector<float> ca((size_t)n * 3, 0.f);
  std::vector<float> chir((size_t)n * 18, 0.f);
  std::vector<float> out((size_t)n * 18, 0.f);
  std::vector<float> pad = {1.f, 1.f, 0.f};
  std::vector<int> frames((size_t)n * 6 * fw, -1);
  std::vector<int> owners((size_t)n * 6, -1);

  // Valid active frame at token 0, slot 0.
  frames[0] = 0;
  frames[1] = 1;
  frames[2] = 2;
  frames[3] = -1;
  frames[4] = 0;
  owners[0] = 0;
  owners[1] = n * 6 - 1;
  // Padded token 2 is skipped during frame iteration.
  frames[((size_t)2 * 6) * fw] = 999;

  std::string err;
  CHECK(rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size(), frames.data(), frames.size(),
                                        owners.data(), owners.size(), pad.data(), out.data(), err));

  // Short buffers and null pointers.
  CHECK(!rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size() - 1, frames.data(), frames.size(),
                                         owners.data(), owners.size(), pad.data(), out.data(), err));
  CHECK(!rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size(), frames.data(), frames.size() - 1,
                                         owners.data(), owners.size(), pad.data(), out.data(), err));
  CHECK(!rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size(), frames.data(), frames.size(),
                                         owners.data(), owners.size() - 1, pad.data(), out.data(), err));
  CHECK(!rfd4p_val::validateChiralInputs(n, fw, nullptr, chir.data(), chir.size(), frames.data(), frames.size(),
                                         owners.data(), owners.size(), pad.data(), out.data(), err));

  // Out-of-range origins, neighbours, and owners must fail loudly (no silent skip).
  {
    auto bad = frames;
    bad[0] = n;
    CHECK(!rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size(), bad.data(), bad.size(),
                                           owners.data(), owners.size(), pad.data(), out.data(), err));
    bad[0] = -2;
    CHECK(!rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size(), bad.data(), bad.size(),
                                           owners.data(), owners.size(), pad.data(), out.data(), err));
  }
  {
    auto bad = frames;
    bad[1] = -1;  // origin1 has no sentinel once origin0 is active
    CHECK(!rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size(), bad.data(), bad.size(),
                                           owners.data(), owners.size(), pad.data(), out.data(), err));
    bad[1] = n;
    CHECK(!rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size(), bad.data(), bad.size(),
                                           owners.data(), owners.size(), pad.data(), out.data(), err));
  }
  {
    auto bad = frames;
    bad[3] = n;
    CHECK(!rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size(), bad.data(), bad.size(),
                                           owners.data(), owners.size(), pad.data(), out.data(), err));
    bad[3] = -2;
    CHECK(!rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size(), bad.data(), bad.size(),
                                           owners.data(), owners.size(), pad.data(), out.data(), err));
  }
  {
    auto badOwners = owners;
    badOwners[2] = n * 6;
    CHECK(!rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size(), frames.data(), frames.size(),
                                           badOwners.data(), badOwners.size(), pad.data(), out.data(), err));
    badOwners[2] = -2;
    CHECK(!rfd4p_val::validateChiralInputs(n, fw, ca.data(), chir.data(), chir.size(), frames.data(), frames.size(),
                                           badOwners.data(), badOwners.size(), pad.data(), out.data(), err));
  }
}

void testAttnIdxAndIndexRanges() {
  std::string err;
  const int goodAttn[] = {0, 2, 4};
  CHECK(rfd4p_val::validateAttnIdx(goodAttn, 3, 5, false, err));
  CHECK(rfd4p_val::validateAttnIdx(nullptr, 0, 5, true, err));
  CHECK(!rfd4p_val::validateAttnIdx(nullptr, 0, 5, false, err));
  CHECK(!rfd4p_val::validateAttnIdx(nullptr, 1, 5, true, err));
  CHECK(!rfd4p_val::validateAttnIdx(goodAttn, -1, 5, true, err));
  CHECK(!rfd4p_val::validateAttnIdx(goodAttn, 6, 5, true, err));
  CHECK(!rfd4p_val::validateAttnIdx(goodAttn, 1, 0, true, err));

  const int negAttn[] = {0, -1};
  CHECK(!rfd4p_val::validateAttnIdx(negAttn, 2, 5, false, err));
  const int oobAttn[] = {0, 5};
  CHECK(!rfd4p_val::validateAttnIdx(oobAttn, 2, 5, false, err));
  const int dupAttn[] = {2, 2};
  CHECK(!rfd4p_val::validateAttnIdx(dupAttn, 2, 5, false, err));

  const int seq[] = {0, 146, 200};
  const float mask[] = {1.f, 1.f, 0.f};
  CHECK(rfd4p_val::validateIndexRange(seq, 3, 147, mask, "residue_type", err));
  CHECK(!rfd4p_val::validateIndexRange(seq, 3, 147, nullptr, "residue_type", err));
  const int negSeq[] = {-1, 1};
  CHECK(!rfd4p_val::validateIndexRange(negSeq, 2, 147, nullptr, "residue_type", err));

  std::vector<int> elem(2 * 37, 0);
  std::vector<float> atomMask(2 * 37, 0.f);
  elem[1] = 118;
  atomMask[1] = 1.f;
  elem[5] = 999;  // absent atom ignored
  CHECK(rfd4p_val::validatePresentAtomRange(elem.data(), atomMask.data(), 2, 37, 119, "element", err));
  atomMask[5] = 1.f;
  CHECK(!rfd4p_val::validatePresentAtomRange(elem.data(), atomMask.data(), 2, 37, 119, "element", err));
  elem[5] = -1;
  CHECK(!rfd4p_val::validatePresentAtomRange(elem.data(), atomMask.data(), 2, 37, 119, "element", err));
}

void testEncoderLayout() {
  rfd4p_val::EncLayoutParams p{};
  p.fdim = 1587;
  p.ttDim = 32;
  p.chDim = 16;
  p.oAbs = 32;
  p.oRel = 180;
  p.oChain = 328;
  p.oBonds = 329;
  p.oElCh = 699;
  p.ttRows = 8;
  p.ttEmbDim = 32;
  p.elRows = 119;
  p.elDim = 8;
  p.chRows = 11;
  p.chEmbDim = 16;

  std::string err;
  CHECK(rfd4p_val::validateEncoderLayout(p, err));

  auto bad = p;
  bad.elDim = 7;
  CHECK(!rfd4p_val::validateEncoderLayout(bad, err));

  bad = p;
  bad.chRows = 10;
  CHECK(!rfd4p_val::validateEncoderLayout(bad, err));

  bad = p;
  bad.ttDim = 33;
  CHECK(!rfd4p_val::validateEncoderLayout(bad, err));

  bad = p;
  bad.oAbs = p.fdim - 147;
  CHECK(!rfd4p_val::validateEncoderLayout(bad, err));

  bad = p;
  bad.oRel = -1;
  CHECK(!rfd4p_val::validateEncoderLayout(bad, err));

  bad = p;
  bad.oChain = p.fdim;
  CHECK(!rfd4p_val::validateEncoderLayout(bad, err));

  bad = p;
  bad.oBonds = p.fdim - 369;
  CHECK(!rfd4p_val::validateEncoderLayout(bad, err));

  bad = p;
  bad.oElCh = p.fdim - 37 * 24 + 1;
  CHECK(!rfd4p_val::validateEncoderLayout(bad, err));
}

void testExpectedNoiseLen() {
  const int stoch[] = {1, 0, 1, 1, 0, 1};  // 3 steps
  size_t len = 0;

  // Unconditional: initial (n*3 + g*3 + n*L) + steps (bb, bb+ll, ll)
  CHECK(rfd4p_val::expectedNoiseLen(10, 32, 3, 2, false, false, stoch, len));
  CHECK(len == (30 + 6 + 320) + (30) + (30 + 320) + (320));

  // Partial (non-inverse): initial (ll + bb + ll + g*3) + same step draws
  CHECK(rfd4p_val::expectedNoiseLen(10, 32, 3, 2, true, false, stoch, len));
  CHECK(len == (320 + 30 + 320 + 6) + (30) + (30 + 320) + (320));

  // Inverse (requires partial): adds initial (bb + g*3) and (steps - 1) * (bb + g*3)
  CHECK(rfd4p_val::expectedNoiseLen(10, 32, 3, 2, true, true, stoch, len));
  CHECK(len == (320 + 30 + 320 + 6) + (30 + 6) + (30) + (30 + 320) + (320) + 2 * (30 + 6));

  // Invalid combinations refused.
  CHECK(!rfd4p_val::expectedNoiseLen(10, 32, 3, 2, false, true, stoch, len));
  CHECK(!rfd4p_val::expectedNoiseLen(0, 32, 3, 2, false, false, stoch, len));
  CHECK(!rfd4p_val::expectedNoiseLen(10, 0, 3, 2, false, false, stoch, len));
  CHECK(!rfd4p_val::expectedNoiseLen(10, 32, 0, 2, false, false, stoch, len));
  CHECK(!rfd4p_val::expectedNoiseLen(10, 32, 3, 2, false, false, nullptr, len));
}

void testBufGuard() {
  struct VecReleaser {
    std::vector<const void*>* log = nullptr;
    void operator()(const void* p) const noexcept {
      if (log) log->push_back(p);
    }
  };
  std::vector<const void*> released;
  using MockGuard = rfd4p_val::BasicBufGuard<VecReleaser>;

  int a = 1, b = 2, c = 3;
  {
    MockGuard g(VecReleaser{&released});
    CHECK(g.track<int>(nullptr) == nullptr);
    CHECK(g.track(&a) == &a);
    CHECK(g.track(&b) == &b);
    CHECK(g.size() == 2);

    // Move construction transfers ownership without double-releasing.
    MockGuard moved(std::move(g));
    CHECK(g.size() == 0);
    CHECK(moved.size() == 2);
    CHECK(moved.track(&c) == &c);

    // Explicit clear is idempotent and releases in LIFO order.
    moved.clear();
    CHECK(moved.size() == 0);
    CHECK(released.size() == 3);
    CHECK(released[0] == &c && released[1] == &b && released[2] == &a);
  }
  CHECK(released.size() == 3);

  // Move assignment releases the previous target's buffers first.
  released.clear();
  {
    MockGuard g1(VecReleaser{&released});
    MockGuard g2(VecReleaser{&released});
    g1.track(&a);
    g2.track(&b);
    g1 = std::move(g2);
    CHECK(released.size() == 1 && released[0] == &a);
    CHECK(g1.size() == 1 && g2.size() == 0);
  }
  CHECK(released.size() == 2 && released[1] == &b);

  // Real heap allocations released cleanly across exception unwind (checked by ASan/LSan).
  struct HeapReleaser {
    int* count = nullptr;
    void operator()(const void* p) const noexcept {
      delete[] static_cast<const float*>(p);
      if (count) ++(*count);
    }
  };
  int freed = 0;
  bool caught = false;
  try {
    rfd4p_val::BasicBufGuard<HeapReleaser> guard(HeapReleaser{&freed});
    float* p1 = guard.track(new float[16]());
    float* p2 = guard.track(new float[32]());
    p1[0] = 1.f;
    p2[31] = 2.f;
    throw std::runtime_error("simulated validation failure");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  CHECK(caught);
  CHECK(freed == 2);
}

}  // namespace

int main() {
  testCheckedArithmeticAndTensorLen();
  testDistSpan();
  testChiralSpanAndInputs();
  testAttnIdxAndIndexRanges();
  testEncoderLayout();
  testExpectedNoiseLen();
  testBufGuard();
  if (g_failed != 0) {
    std::fprintf(stderr, "rfd4p_input_validation_test: %d check(s) failed\n", g_failed);
    return 1;
  }
  std::printf("rfd4p_input_validation_test: all checks passed\n");
  return 0;
}
