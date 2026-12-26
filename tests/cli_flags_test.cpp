// Host ASan/UBSan test for strict CLI numeric flag parsers in core/host.h.
#include "host.h"
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>

int main() {
  using mt::parseScheduleSplit;
  using mt::parseStrictDouble;
  using mt::parseStrictInt;

  // parseStrictInt: valid values and boundary values.
  {
    int v = -1;
    assert(parseStrictInt("--steps", "1", 1, 100000, v) && v == 1);
    assert(parseStrictInt("--steps", "100000", 1, 100000, v) && v == 100000);
    assert(parseStrictInt("--recycles", "0", 0, 1000, v) && v == 0);
    assert(parseStrictInt("--msa", "2147483647", 1, INT_MAX, v) && v == INT_MAX);
  }

  // parseStrictInt: reject empty, leading sign/whitespace, trailing garbage, out of range, overflow.
  {
    const char* bad[] = {"", " ", "+5", " 5", "\t5", "\n20", "\r20", "\v20", "\f20", "5x", "5 ", "0", "-1", "100001", "999999999999999999999"};
    for (const char* s : bad) {
      int v = 77;
      assert(!parseStrictInt("--steps", s, 1, 100000, v));
      assert(v == 77);
    }
    int v = 77;
    assert(!parseStrictInt("--steps", nullptr, 1, 100000, v) && v == 77);
  }

  // parseStrictDouble: valid values (inclusive and exclusive min).
  {
    double v = -1.0;
    assert(parseStrictDouble("--tolerance", "0", 0.0, true, v) && v == 0.0);
    assert(parseStrictDouble("--tolerance", "0.5", 0.0, true, v) && std::abs(v - 0.5) < 1e-12);
    assert(parseStrictDouble("--step-scale", "1.5", 0.0, false, v) && std::abs(v - 1.5) < 1e-12);
  }

  // parseStrictDouble: reject 0 for exclusive >0, negatives, NaN/Inf, hex floats, leading sign/whitespace, trailing garbage.
  {
    const char* badExcl[] = {"", "0", "-0.0", "-1.0", "+1.0", " 1.0", "\t1.0", "\n160", "\r160", "0x10", "0X1p4", "-0x10", "1.0x", "nan", "NaN", "inf", "-inf", "1e9999"};
    for (const char* s : badExcl) {
      double v = 3.25;
      assert(!parseStrictDouble("--step-scale", s, 0.0, false, v));
      assert(v == 3.25);
    }
    double v = 3.25;
    assert(!parseStrictDouble("--tolerance", "-0.01", 0.0, true, v) && v == 3.25);
    assert(!parseStrictDouble("--tolerance", "nan", 0.0, true, v) && v == 3.25);
    assert(!parseStrictDouble("--tolerance", "inf", 0.0, true, v) && v == 3.25);
    assert(!parseStrictDouble("--tolerance", "0x0", 0.0, true, v) && v == 3.25);
  }

  // parseScheduleSplit: valid and invalid `<A>:<steps above>`.
  {
    double a = -1.0;
    int k = -1;
    assert(parseScheduleSplit("1.5:20", a, k) && std::abs(a - 1.5) < 1e-12 && k == 20);
    const char* bad[] = {
        "", ":", "1:", ":2", "0:5", "-1:5", "nan:5", "inf:5", "+1:5", " 1:5", "\n1:5", "0x1:5",
        "1:+5", "1: 5", "1:\n5", "1:0", "1:-2", "1:100001", "1x:5", "1:5x", "1:5:3",
    };
    for (const char* s : bad) {
      double aa = 2.0;
      int kk = 9;
      assert(!parseScheduleSplit(s, aa, kk));
      assert(aa == 2.0 && kk == 9);
    }
  }

  printf("cli_flags_test: PASS\n");
  return 0;
}
