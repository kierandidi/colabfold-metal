// core/host.h
#include "host.h"
#include "core.h"
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace mt {
bool parseStrictInt(const char* flag, const char* s, int minVal, int maxVal, int& out) {
  if (!s || !*s || s[0] == '+' || s[0] == ' ' || s[0] == '\t') {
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
bool parseStrictU64(const char* flag, const char* s, uint64_t& out) {
  if (!s || !*s || s[0] == '-' || s[0] == '+' || s[0] == ' ' || s[0] == '\t') {
    fprintf(stderr, "%s=%s: expected non-negative integer\n", flag, s ? s : "");
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = strtoull(s, &end, 10);
  if (errno == ERANGE || end == s || *end != '\0') {
    fprintf(stderr, "%s=%s: expected non-negative integer\n", flag, s);
    return false;
  }
  out = (uint64_t)v;
  return true;
}
bool parseStrictDouble(const char* flag, const char* s, double minVal, bool inclusive, double& out) {
  if (!s || !*s || s[0] == '+' || s[0] == ' ' || s[0] == '\t') {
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
bool parseScheduleSplit(const char* s, double& splitAt, int& splitAbove) {
  if (!s || !*s) { fprintf(stderr, "--schedule-split=<A>:<steps above>, not empty\n"); return false; }
  const char* colon = strchr(s, ':');
  if (!colon || colon == s || !colon[1]) {
    fprintf(stderr, "--schedule-split=<A>:<steps above>, not %s\n", s);
    return false;
  }
  std::string aStr(s, (size_t)(colon - s));
  const char* kStr = colon + 1;
  if (aStr[0] == '+' || aStr[0] == ' ' || aStr[0] == '\t' ||
      kStr[0] == '+' || kStr[0] == ' ' || kStr[0] == '\t') {
    fprintf(stderr, "--schedule-split=<A>:<steps above>, not %s\n", s);
    return false;
  }
  double a = 0; int k = 0;
  char* endA = nullptr; errno = 0;
  a = strtod(aStr.c_str(), &endA);
  const bool aRange = (errno == ERANGE);
  char* endK = nullptr; errno = 0;
  const long kl = strtol(kStr, &endK, 10);
  const bool kRange = (errno == ERANGE);
  if (aRange || kRange || endA == aStr.c_str() || *endA != '\0' || !std::isfinite(a) || a <= 0.0 ||
      endK == kStr || *endK != '\0' || kl < 1 || kl > 100000) {
    fprintf(stderr, "--schedule-split=<A>:<steps above>, not %s\n", s);
    return false;
  }
  k = (int)kl;
  splitAt = a;
  splitAbove = k;
  return true;
}
void writeWhole(const std::string& path, const void* data, size_t bytes) {
  if (path == "/dev/null") return;
  const std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) die("cannot write %s: %s", path.c_str(), strerror(errno));
  const bool wrote = bytes == 0 || fwrite(data, 1, bytes, f) == bytes;
  const int closed = fclose(f);
  if (!wrote || closed != 0 || rename(tmp.c_str(), path.c_str()) != 0) {
    const int err = errno;
    unlink(tmp.c_str());
    die("cannot write %s: %s", path.c_str(), strerror(err ? err : EIO));
  }
}
bool framesDirReady(const std::string& dir) {
  for (size_t at = 1; at <= dir.size(); ++at)
    if (at == dir.size() || dir[at] == '/') mkdir(dir.substr(0, at).c_str(), 0755);
  struct stat st;
  if (stat(dir.c_str(), &st) || !S_ISDIR(st.st_mode)) {
    fprintf(stderr, "--frames=%s: not a directory, and one cannot be made there\n", dir.c_str());
    return false;
  }
  return true;
}
FILE* openNpy(const std::string& path, const std::vector<size_t>& shape) {
  std::string dims;
  for (size_t k = 0; k < shape.size(); ++k) dims += std::to_string(shape[k]) + (shape.size() == 1 || k + 1 < shape.size() ? "," : "");
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
  header += std::string((64 - (10 + header.size() + 1) % 64) % 64, ' ') + "\n";
  const std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) die("cannot write %s: %s", path.c_str(), strerror(errno));
  const unsigned short len = (unsigned short)header.size();
  if (fwrite("\x93NUMPY\x01\x00", 1, 8, f) != 8 || fwrite(&len, 2, 1, f) != 1 || fwrite(header.data(), 1, header.size(), f) != header.size()) {
    const int err = errno;
    fclose(f);
    unlink(tmp.c_str());
    die("cannot write %s: %s", path.c_str(), strerror(err ? err : EIO));
  }
  return f;
}
void closeNpy(FILE* f, const std::string& path) {
  const std::string tmp = path + ".tmp";
  if (fclose(f) != 0 || rename(tmp.c_str(), path.c_str()) != 0) {
    const int err = errno;
    unlink(tmp.c_str());
    die("cannot write %s: %s", path.c_str(), strerror(err ? err : EIO));
  }
}
void softmaxRows(float* rows, size_t count, int bins) {
  for (size_t q = 0; q < count; ++q) {
    float* r = rows + q * bins; float mx = r[0];
    for (int b = 1; b < bins; ++b) mx = std::max(mx, r[b]);
    double sum = 0; for (int b = 0; b < bins; ++b) { r[b] = std::exp(r[b] - mx); sum += r[b]; }
    for (int b = 0; b < bins; ++b) r[b] = (float)(r[b] / sum);
  }
}
void bestRotation(const std::vector<double>& moving, const std::vector<double>& fixed, double R[9]) {
  double S[3][3] = {};
  for (size_t i = 0; i + 2 < moving.size(); i += 3)
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) S[a][b] += moving[i + a] * fixed[i + b];
  double N[4][4] = {
    {S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
    {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
    {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
    {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}};
  double V[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = 0; for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) off += N[p][q] * N[p][q];
    if (off < 1e-22) break;
    for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) {
      if (std::fabs(N[p][q]) < 1e-300) continue;
      double theta = (N[q][q] - N[p][p]) / (2 * N[p][q]);
      double t = (theta >= 0 ? 1 : -1) / (std::fabs(theta) + std::sqrt(theta * theta + 1)), c = 1 / std::sqrt(t * t + 1), sn = t * c;
      for (int k = 0; k < 4; ++k) { double a = N[k][p], b = N[k][q]; N[k][p] = c * a - sn * b; N[k][q] = sn * a + c * b; }
      for (int k = 0; k < 4; ++k) { double a = N[p][k], b = N[q][k]; N[p][k] = c * a - sn * b; N[q][k] = sn * a + c * b; }
      for (int k = 0; k < 4; ++k) { double a = V[k][p], b = V[k][q]; V[k][p] = c * a - sn * b; V[k][q] = sn * a + c * b; }
    }
  }
  int best = 0; for (int k = 1; k < 4; ++k) if (N[k][k] > N[best][best]) best = k;
  double w = V[0][best], x = V[1][best], y = V[2][best], z = V[3][best];
  double R0[9] = {w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z};
  for (int k = 0; k < 9; ++k) R[k] = R0[k];
}
std::string SERVE_DONE_PATH;
void serveJobs(const char* port, const std::string& dir,
               const std::function<int(const std::string&, const std::vector<std::string>&)>& fold) {
  printf("%s: serving %s\n", port, dir.c_str()); fflush(stdout);
  // (a server outlives nothing: macOS has no PR_SET_PDEATHSIG, so when whoever started it - LocalFold's python/localfold/worker.py, which a
  // page's Stop kills - is gone, it is re-parented and stops, giving the GPU's memory back)
  const pid_t parent = getppid();
  for (;;) {
    if (getppid() != parent) { printf("%s: its parent is gone, stopping\n", port); return; }
    std::string id;
    if (DIR* d = opendir(dir.c_str())) {
      std::vector<std::string> jobs;
      while (dirent* e = readdir(d)) {
        std::string file = e->d_name;
        if (file.size() > 4 && file.substr(file.size() - 4) == ".job") jobs.push_back(file.substr(0, file.size() - 4));
      }
      closedir(d);
      if (!jobs.empty()) { std::sort(jobs.begin(), jobs.end()); id = jobs[0]; }
    }
    if (id.empty()) { usleep(2000); continue; }
    std::string base = dir + "/" + id;
    std::ifstream job(base + ".job");
    std::string input, line; std::getline(job, input);
    std::vector<std::string> flags; while (std::getline(job, line)) if (!line.empty()) flags.push_back(line);
    job.close(); unlink((base + ".job").c_str());
    if (input == "quit") { printf("%s: stopped\n", port); return; }
    fflush(stdout); fflush(stderr);
    int saved = dup(1), savedErr = dup(2), log = open((base + ".log").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (log >= 0) { dup2(log, 1); dup2(log, 2); close(log); }
    SERVE_DONE_PATH = base + ".done";
    int code = 1;
    try {
      code = fold(input, flags);
    } catch (const JobFailure&) {
      code = 1;
      mt::sync();
      mt::releaseScratch();
    } catch (const std::exception& e) {
      fprintf(stderr, "localfold-metal: %s\n", e.what());
      code = 1;
      mt::sync();
      mt::releaseScratch();
    }
    SERVE_DONE_PATH.clear();
    fflush(stdout); fflush(stderr); dup2(saved, 1); dup2(savedErr, 2); close(saved); close(savedErr);
    const std::string doneTmp = base + ".done.tmp";
    const std::string donePath = base + ".done";
    FILE* df = fopen(doneTmp.c_str(), "w");
    int doneErr = df ? 0 : (errno ? errno : EIO);
    if (df) {
      if (fprintf(df, "%d\n", code) < 0 || fflush(df) != 0) doneErr = errno ? errno : EIO;
      if (fclose(df) != 0 && !doneErr) doneErr = errno ? errno : EIO;
      if (!doneErr && rename(doneTmp.c_str(), donePath.c_str()) != 0) doneErr = errno ? errno : EIO;
    }
    if (doneErr) {
      unlink(doneTmp.c_str());
      fprintf(stderr, "%s: fatal: failed to publish %s: %s\n", port, donePath.c_str(), strerror(doneErr));
      fflush(stderr);
      _exit(1);
    }
  }
}
}  // namespace mt
