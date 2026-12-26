// Host pieces every native port's driver shares: a file written whole, the frames' superposition, and the resident
// --serve mode the worker drives.
#pragma once
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace mt {
// strict CLI numeric parsers: reject empty, NaN/Inf, hex floats, out-of-range, leading sign/whitespace, and trailing characters
inline bool isHexFloatPrefix(const char* s) {
  if (!s) return false;
  if (s[0] == '-') ++s;
  return s[0] == '0' && (s[1] == 'x' || s[1] == 'X');
}
inline bool parseStrictInt(const char* flag, const char* s, int minVal, int maxVal, int& out) {
  if (!s || !*s || s[0] == '+' || std::isspace((unsigned char)s[0])) {
    fprintf(stderr, "%s=%s: expected integer\n", flag, s ? s : "");
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const long v = strtol(s, &end, 10);
  if (errno == ERANGE || end == s || *end != '\0' || v < minVal || v > maxVal) {
    if (maxVal == INT_MAX) fprintf(stderr, "%s=%s: expected integer >= %d\n", flag, s, minVal);
    else fprintf(stderr, "%s=%s: expected integer in [%d, %d]\n", flag, s, minVal, maxVal);
    return false;
  }
  out = (int)v;
  return true;
}
inline bool parseStrictDouble(const char* flag, const char* s, double minVal, bool inclusive, double& out) {
  if (!s || !*s || s[0] == '+' || std::isspace((unsigned char)s[0]) || isHexFloatPrefix(s)) {
    fprintf(stderr, "%s=%s: expected finite number\n", flag, s ? s : "");
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const double v = strtod(s, &end);
  const bool ok = inclusive ? (v >= minVal) : (v > minVal);
  if (errno == ERANGE || end == s || *end != '\0' || !std::isfinite(v) || !ok) {
    fprintf(stderr, "%s=%s: expected finite number %s %.6g\n", flag, s, inclusive ? ">=" : ">", minVal);
    return false;
  }
  out = v;
  return true;
}
inline bool parseScheduleSplit(const char* s, double& splitAt, int& splitAbove) {
  if (!s || !*s) { fprintf(stderr, "--schedule-split=<A>:<steps above>, not empty\n"); return false; }
  const char* colon = strchr(s, ':');
  if (!colon || colon == s || !colon[1]) {
    fprintf(stderr, "--schedule-split=<A>:<steps above>, not %s\n", s);
    return false;
  }
  std::string aStr(s, (size_t)(colon - s));
  const char* kStr = colon + 1;
  if (aStr[0] == '+' || std::isspace((unsigned char)aStr[0]) || isHexFloatPrefix(aStr.c_str()) ||
      kStr[0] == '+' || std::isspace((unsigned char)kStr[0])) {
    fprintf(stderr, "--schedule-split=<A>:<steps above>, not %s\n", s);
    return false;
  }
  char* endA = nullptr; errno = 0;
  const double a = strtod(aStr.c_str(), &endA);
  const bool aRange = (errno == ERANGE);
  char* endK = nullptr; errno = 0;
  const long kl = strtol(kStr, &endK, 10);
  const bool kRange = (errno == ERANGE);
  if (aRange || kRange || endA == aStr.c_str() || *endA != '\0' || !std::isfinite(a) || a <= 0.0 ||
      endK == kStr || *endK != '\0' || kl < 1 || kl > 100000) {
    fprintf(stderr, "--schedule-split=<A>:<steps above>, not %s\n", s);
    return false;
  }
  splitAt = a;
  splitAbove = (int)kl;
  return true;
}
// written to <path>.tmp and renamed into place: a reader never sees part of it
void writeWhole(const std::string& path, const void* data, size_t bytes);
// --frames=<dir>: made (and its parents) where it is not there, refused by name where it cannot be (cuda/'s framesDirReady)
bool framesDirReady(const std::string& dir);
// --save-distogram's file: a float32 NumPy .npy (format 1.0, the header padded to 64 bytes), streamed - opened at
// <path>.tmp with its header, appended to, and renamed into place by closeNpy (cuda/af3's writeNpy, as a stream)
FILE* openNpy(const std::string& path, const std::vector<size_t>& shape);
void closeNpy(FILE* f, const std::string& path);
// each row of `bins` logits replaced by its softmax, max-shifted with the sum in double (cuda/af3's --save-distogram)
void softmaxRows(float* rows, size_t count, int bins);
// the rotation taking `moving` onto `fixed` (both centred, xyz triples), Horn's quaternion
void bestRotation(const std::vector<double>& moving, const std::vector<double>& fixed, double R[9]);
// --serve=<dir>: stay up, the weights resident, folding each <id>.job dropped there (its first line the input directory,
// then its flags a line); its output in <id>.log and its exit code in <id>.done. A job whose input is "quit" stops it.
// ...and a fatal error (die) inside a job writes that job's <id>.done with its code before the process ends - exit()
// could hang in teardown, and a client waited on a .done nobody wrote (cuda/'s lfExit, colabfold-cuda 354b8e6)
extern std::string SERVE_DONE_PATH;
void serveJobs(const char* port, const std::string& dir,
               const std::function<int(const std::string& input, const std::vector<std::string>& flags)>& fold);
}  // namespace mt
