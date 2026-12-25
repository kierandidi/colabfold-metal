// Host ASan/UBSan test for serveJobs failure isolation, checked host I/O, and uploadNew RAII cleanup.
#include "core.h"
#include "host.h"
#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
int g_syncCalls = 0;
int g_releaseScratchCalls = 0;
bool g_failUpload = false;
std::set<const void*> g_liveAllocs;
}  // namespace

namespace mt {
void die(const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  throw JobFailure(buf);
}
void* alloc(size_t bytes) {
  void* p = std::calloc(1, std::max<size_t>(bytes, 1));
  assert(p != nullptr);
  g_liveAllocs.insert(p);
  return p;
}
void release(const void* p) {
  if (!p) return;
  auto it = g_liveAllocs.find(p);
  assert(it != g_liveAllocs.end());
  g_liveAllocs.erase(it);
  std::free(const_cast<void*>(p));
}
void upload(void* dst, const void* src, size_t bytes) {
  if (g_failUpload) die("simulated upload failure");
  if (bytes) std::memcpy(dst, src, bytes);
}
void sync() { ++g_syncCalls; }
void releaseScratch(std::initializer_list<const char*>) { ++g_releaseScratchCalls; }
}  // namespace mt

namespace {
namespace fs = std::filesystem;

struct TempDir {
  fs::path path;
  explicit TempDir(const char* tag) {
    path = fs::temp_directory_path() / (std::string("cf_metal_serve_test_") + tag + "_" + std::to_string(std::rand()));
    fs::create_directories(path);
  }
  ~TempDir() { fs::remove_all(path); }
};

void dropJob(const fs::path& dir, const std::string& id, const std::string& body) {
  const fs::path tmp = dir / (id + ".job.tmp");
  const fs::path dst = dir / (id + ".job");
  {
    std::ofstream out(tmp, std::ios::binary);
    out << body;
  }
  fs::rename(tmp, dst);
}

std::string readDone(const fs::path& dir, const std::string& id) {
  std::ifstream in(dir / (id + ".done"));
  assert(in.good());
  std::string line;
  std::getline(in, line);
  return line;
}
}  // namespace

int main() {
  // 1. writeWhole fails loudly on unwritable path, succeeds on /dev/null and normal paths.
  {
    TempDir d("write");
    bool threw = false;
    try {
      mt::writeWhole((d.path / "missing_dir" / "out.pdb").string(), "abc", 3);
    } catch (const mt::JobFailure&) {
      threw = true;
    }
    assert(threw);

    mt::writeWhole("/dev/null", "abc", 3);

    const fs::path ok = d.path / "ok.txt";
    mt::writeWhole(ok.string(), "hello", 5);
    assert(fs::exists(ok) && !fs::exists(ok.string() + ".tmp"));
  }

  // 2. openNpy / closeNpy throw via die() and clean up .tmp instead of calling exit(1).
  {
    TempDir d("npy");
    bool threwOpen = false;
    try {
      (void)mt::openNpy((d.path / "missing_dir" / "x.npy").string(), {2, 2});
    } catch (const mt::JobFailure&) {
      threwOpen = true;
    }
    assert(threwOpen);

    const fs::path dirAsFile = d.path / "existing_dir";
    fs::create_directory(dirAsFile);
    FILE* f = mt::openNpy(dirAsFile.string(), {2});
    bool threwClose = false;
    try {
      mt::closeNpy(f, dirAsFile.string());
    } catch (const mt::JobFailure&) {
      threwClose = true;
    }
    assert(threwClose);
    assert(!fs::exists(dirAsFile.string() + ".tmp"));
  }

  // 3. uploadNew releases its allocation if upload() throws JobFailure.
  {
    const float src[4] = {1.f, 2.f, 3.f, 4.f};
    g_failUpload = true;
    bool threw = false;
    try {
      (void)mt::uploadNew(src, 4);
    } catch (const mt::JobFailure&) {
      threw = true;
    }
    g_failUpload = false;
    assert(threw);
    assert(g_liveAllocs.empty());
  }

  // 4. serveJobs isolates JobFailure and std::exception, cleans scratch, and keeps serving.
  {
    TempDir d("serve");
    dropJob(d.path, "0001", "job_die\n");
    dropJob(d.path, "0002", "job_std\n");
    dropJob(d.path, "0003", "job_ok\n");
    dropJob(d.path, "0004", "quit\n");

    g_syncCalls = 0;
    g_releaseScratchCalls = 0;
    int seen = 0;
    mt::serveJobs("testport", d.path.string(), [&](const std::string& input, const std::vector<std::string>&) -> int {
      ++seen;
      if (input == "job_die") mt::die("bad input");
      if (input == "job_std") throw std::runtime_error("unexpected host error");
      assert(input == "job_ok");
      return 0;
    });
    assert(seen == 3);
    assert(g_syncCalls == 2);
    assert(g_releaseScratchCalls == 2);
    assert(readDone(d.path, "0001") == "1");
    assert(readDone(d.path, "0002") == "1");
    assert(readDone(d.path, "0003") == "0");
    assert(mt::SERVE_DONE_PATH.empty());
  }

  printf("serve_job_isolation_test: PASS\n");
  return 0;
}
