// Host pieces every native port's driver shares: a file written whole, the frames' superposition, and the resident
// --serve mode the worker drives.
#pragma once
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace mt {
// strict CLI numeric parsers: reject empty, leading whitespace/junk, trailing garbage, ERANGE, and out-of-range values
inline bool parseIntArg(const char* flag, const char* s, int lo, int hi, int& out) {
  if (!s || !*s || std::isspace((unsigned char)*s)) {
    fprintf(stderr, "%s: invalid integer '%s'\n", flag, s ? s : "");
    return false;
  }
  errno = 0;
  char* end = nullptr;
  long long v = std::strtoll(s, &end, 10);
  if (errno == ERANGE || end == s || *end != '\0' || v < lo || v > hi) {
    fprintf(stderr, "%s: invalid integer '%s' (expected %d..%d)\n", flag, s, lo, hi);
    return false;
  }
  out = (int)v;
  return true;
}
inline bool parseU64Arg(const char* flag, const char* s, uint64_t& out) {
  if (!s || !*s || *s == '-' || *s == '+' || std::isspace((unsigned char)*s)) {
    fprintf(stderr, "%s: invalid unsigned integer '%s'\n", flag, s ? s : "");
    return false;
  }
  errno = 0;
  char* end = nullptr;
  unsigned long long v = std::strtoull(s, &end, 10);
  if (errno == ERANGE || end == s || *end != '\0') {
    fprintf(stderr, "%s: invalid unsigned integer '%s'\n", flag, s);
    return false;
  }
  out = (uint64_t)v;
  return true;
}
inline bool parseDoubleArg(const char* flag, const char* s, double lo, double hi, double& out) {
  if (!s || !*s || std::isspace((unsigned char)*s)) {
    fprintf(stderr, "%s: invalid number '%s'\n", flag, s ? s : "");
    return false;
  }
  errno = 0;
  char* end = nullptr;
  double v = std::strtod(s, &end);
  if (errno == ERANGE || end == s || *end != '\0' || !std::isfinite(v) || v < lo || v > hi) {
    fprintf(stderr, "%s: invalid number '%s'\n", flag, s);
    return false;
  }
  out = v;
  return true;
}
inline bool parseSeedsList(const char* flag, const std::string& arg, std::vector<uint64_t>& out) {
  out.clear();
  if (arg.empty()) { fprintf(stderr, "%s: empty seed list\n", flag); return false; }
  size_t pos = 0;
  while (pos <= arg.size()) {
    size_t comma = arg.find(',', pos);
    std::string part = comma == std::string::npos ? arg.substr(pos) : arg.substr(pos, comma - pos);
    uint64_t v = 0;
    if (!parseU64Arg(flag, part.c_str(), v)) return false;
    out.push_back(v);
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return !out.empty();
}
inline std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b";  break;
      case '\f': out += "\\f";  break;
      case '\n': out += "\\n";  break;
      case '\r': out += "\\r";  break;
      case '\t': out += "\\t";  break;
      default:
        if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", (unsigned)c); out += b; }
        else out += (char)c;
    }
  }
  return out;
}
// RFC 8259 JSON float emitters: non-finite values (NaN, +-Inf) serialize as null, never bare nan/inf tokens
inline void appendJsonFloat(std::string& dst, double v, const char* fmt = "%.2f") {
  if (!std::isfinite(v)) { dst += "null"; return; }
  char b[384];
  const int n = snprintf(b, sizeof b, fmt, v);
  if (n > 0) dst.append(b, (size_t)n < sizeof b ? (size_t)n : sizeof b - 1);
  else dst += "null";
}
inline std::string jsonFloat(double v, const char* fmt = "%.2f") {
  std::string out;
  appendJsonFloat(out, v, fmt);
  return out;
}
inline void writeJsonFloat(FILE* f, double v, const char* fmt = "%.2f") {
  if (std::isfinite(v)) fprintf(f, fmt, v);
  else fputs("null", f);
}
// True when --out points at /dev/null: discard structure and skip all sibling sidecar files
inline bool isNullOutput(const std::string& path) { return path == "/dev/null"; }
// Strict parser for a fixed-width numeric field in a PDB template: rejects empty/whitespace-only,
// non-numeric text, trailing garbage, ERANGE, non-finite values, and out-of-range magnitudes.
inline bool parseTemplateField(const std::string& field, double& out) {
  const char* s = field.c_str();
  while (*s && std::isspace((unsigned char)*s)) ++s;
  if (!*s) return false;
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (errno == ERANGE || end == s || !std::isfinite(v) || std::fabs(v) > 1e9) return false;
  while (*end && std::isspace((unsigned char)*end)) ++end;
  if (*end != '\0') return false;
  out = v;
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
