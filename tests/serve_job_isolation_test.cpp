// Host ASan/UBSan test for failJob, serveJobs failure isolation, .log open refusal,
// checked host I/O, uploadNew / RAII unwind cleanup, and Model::loadInput / unloadInput isolation.
#include "core.h"
#include "host.h"
#include "model.h"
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
#include <vector>

namespace {
int g_syncCalls = 0;
int g_releaseScratchCalls = 0;
bool g_failUpload = false;
std::set<const void*> g_liveAllocs;

// Sentinel thrown ONLY by the test stub of fatal mt::die() so tests can assert
// that fatal paths hit die() (not JobFailure) without terminating the test runner.
struct FatalDie {
  std::string msg;
};
}  // namespace

namespace mt {
void die(const char* fmt, ...) {
  va_list ap, ap2;
  va_start(ap, fmt);
  va_copy(ap2, ap);
  const int n = vsnprintf(nullptr, 0, fmt, ap);
  va_end(ap);
  std::string msg;
  if (n > 0) {
    msg.resize((size_t)n);
    vsnprintf(msg.data(), (size_t)n + 1, fmt, ap2);
  }
  va_end(ap2);
  throw FatalDie{std::move(msg)};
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
  if (g_failUpload) failJob("simulated upload failure");
  if (bytes) std::memcpy(dst, src, bytes);
}
void* host(const void* p) { return const_cast<void*>(p); }
void copy(void* dst, const void* src, size_t bytes) {
  if (bytes) std::memcpy(dst, src, bytes);
}
void toHalf(const float* x, half* y, size_t n) {
  for (size_t k = 0; k < n; ++k) y[k] = (half)x[k];
}
void toFloat(const half* x, float* y, size_t n) {
  for (size_t k = 0; k < n; ++k) y[k] = (float)x[k];
}
Grid grid1d(size_t n, uint32_t threads) {
  return {(uint32_t)((n + threads - 1) / threads), 1, 1};
}
void dispatch(const char*, const void*, size_t, Grid, uint32_t, size_t, const char*) {}
void* mapFile(const std::string&, size_t* bytes) {
  if (bytes) *bytes = 0;
  return nullptr;
}
void unmapFile(void*) {}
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

struct ServeScope {
  explicit ServeScope(const std::string& donePath) { mt::SERVE_DONE_PATH = donePath; }
  ~ServeScope() { mt::SERVE_DONE_PATH.clear(); }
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

std::string readFile(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  assert(in.good());
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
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
  // 1. Real mt::failJob: throws JobFailure inside a served job, delegates to fatal mt::die outside --serve,
  //    and preserves >1024-byte messages without truncation.
  {
    const std::string longPayload(2400, 'x');
    const std::string expected = "prefix:" + longPayload + ":tail";

    bool hitDie = false;
    try {
      mt::failJob("prefix:%s:tail", longPayload.c_str());
    } catch (const FatalDie& d) {
      hitDie = true;
      assert(d.msg == expected);
      assert(d.msg.size() > 2400);
    }
    assert(hitDie);

    {
      ServeScope scope("/tmp/fake.done");
      bool threwJob = false;
      try {
        mt::failJob("prefix:%s:tail", longPayload.c_str());
      } catch (const mt::JobFailure& e) {
        threwJob = true;
        assert(std::string(e.what()) == expected);
      }
      assert(threwJob);
    }
  }

  // 2. writeWhole: fails via failJob (die outside --serve, JobFailure inside --serve), unlinks .tmp on rename
  //    failure, and succeeds on /dev/null and normal paths.
  {
    TempDir d("write");
    bool hitDie = false;
    try {
      mt::writeWhole((d.path / "missing_dir" / "out.pdb").string(), "abc", 3);
    } catch (const FatalDie&) {
      hitDie = true;
    }
    assert(hitDie);

    {
      ServeScope scope((d.path / "w.done").string());
      bool threwOpen = false;
      try {
        mt::writeWhole((d.path / "missing_dir" / "out.pdb").string(), "abc", 3);
      } catch (const mt::JobFailure&) {
        threwOpen = true;
      }
      assert(threwOpen);

      const fs::path dirTarget = d.path / "dir_target";
      fs::create_directory(dirTarget);
      bool threwRename = false;
      try {
        mt::writeWhole(dirTarget.string(), "abc", 3);
      } catch (const mt::JobFailure&) {
        threwRename = true;
      }
      assert(threwRename);
      assert(!fs::exists(dirTarget.string() + ".tmp"));
    }

    mt::writeWhole("/dev/null", "abc", 3);

    const fs::path ok = d.path / "ok.txt";
    mt::writeWhole(ok.string(), "hello", 5);
    assert(fs::exists(ok) && !fs::exists(ok.string() + ".tmp"));
    assert(readFile(ok) == "hello");
  }

  // 3. openNpy / closeNpy throw JobFailure via failJob inside --serve and unlink .tmp on failure.
  {
    TempDir d("npy");
    ServeScope scope((d.path / "n.done").string());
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

  // 4. uploadNew releases its allocation when upload() fails via failJob.
  {
    ServeScope scope("/tmp/upload.done");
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

  // 5. serveJobs isolates failJob (with >1024B message and RAII guard unwinding) and std::exception,
  //    refuses a job whose .log cannot be opened without running fold(), and keeps serving.
  {
    TempDir d("serve");
    const std::string longDetail(1500, 'q');
    // Pre-create 0003.log as a directory so open("0003.log", O_WRONLY|O_CREAT|O_TRUNC) fails with EISDIR.
    fs::create_directory(d.path / "0003.log");

    dropJob(d.path, "0001", "job_fail\n");
    dropJob(d.path, "0002", "job_std\n");
    dropJob(d.path, "0003", "job_badlog\n");
    dropJob(d.path, "0004", "job_ok\n");
    dropJob(d.path, "0005", "quit\n");

    g_syncCalls = 0;
    g_releaseScratchCalls = 0;
    int seen = 0;
    int guardCleaned = 0;
    bool badLogRan = false;
    mt::serveJobs("testport", d.path.string(), [&](const std::string& input, const std::vector<std::string>&) -> int {
      ++seen;
      struct InputGuard {
        void* buf;
        int* cleaned;
        ~InputGuard() {
          mt::release(buf);
          ++(*cleaned);
        }
      } guard{mt::alloc(64), &guardCleaned};
      if (input == "job_fail") mt::failJob("bad input: %s:END", longDetail.c_str());
      if (input == "job_std") throw std::runtime_error("unexpected host error");
      if (input == "job_badlog") {
        badLogRan = true;
        return 0;
      }
      assert(input == "job_ok");
      printf("ok_fold_output\n");
      return 0;
    });
    assert(!badLogRan);
    assert(seen == 3);
    assert(guardCleaned == 3);
    assert(g_liveAllocs.empty());
    assert(g_syncCalls == 2);
    assert(g_releaseScratchCalls == 2);
    assert(readDone(d.path, "0001") == "1");
    assert(readDone(d.path, "0002") == "1");
    assert(readDone(d.path, "0003") == "1");
    assert(readDone(d.path, "0004") == "0");
    const std::string log1 = readFile(d.path / "0001.log");
    assert(log1.find("localfold-metal: bad input: " + longDetail + ":END") != std::string::npos);
    const std::string log2 = readFile(d.path / "0002.log");
    assert(log2.find("localfold-metal: unexpected host error") != std::string::npos);
    const std::string log4 = readFile(d.path / "0004.log");
    assert(log4.find("ok_fold_output") != std::string::npos);
    assert(mt::SERVE_DONE_PATH.empty());
  }

  // 6. Model::loadInput / unloadInput isolation:
  //    - duplicate metadata or tensor name colliding with resident weights/meta fails via failJob
  //      and preserves resident entries without leaking input buffers or erasing resident state
  //    - truncated model.bin, malformed model.idx lines, and unknown record kinds roll back cleanly
  //    - unloadInput erases only input tensors/meta, frees on-demand f16 conversions, and keeps resident weights/meta
  //    - dim()/f()/h()/i() type mismatches on input tensors (segment == 0) fail via failJob, not die()
  {
    TempDir d("model");
    ServeScope scope((d.path / "m.done").string());
    mt::Model m;

    // Seed resident weight tensor and resident metadata (segment == -1) via real loadBundleWalk.
    const fs::path weightsDir = d.path / "weights";
    const fs::path rawDir = weightsDir / "dummy.bin.zst.raw";
    fs::create_directories(rawDir);
    { std::ofstream(weightsDir / "dummy.bin.zst", std::ios::binary); }
    { std::ofstream(rawDir / "000", std::ios::binary); }
    { std::ofstream out(rawDir / "done", std::ios::binary); out << "000\n"; }
    m.loadBundleWalk(weightsDir.string(), {"m dialect.version 42", "c w/resident 2 3.5 -2.0"});
    const float* wBuf = m.f("w/resident");
    assert(wBuf[0] == 3.5f && wBuf[1] == -2.0f);
    assert(m.meta("dialect.version") == 42.0);
    const size_t baseAllocs = g_liveAllocs.size();
    assert(baseAllocs == 1);

    auto writeInput = [&](const fs::path& dir, const std::string& idxText, const std::vector<uint32_t>& words) {
      fs::create_directories(dir);
      {
        std::ofstream out(dir / "model.idx", std::ios::binary);
        out << idxText;
      }
      {
        std::ofstream out(dir / "model.bin", std::ios::binary);
        if (!words.empty()) out.write((const char*)words.data(), (std::streamsize)(words.size() * 4));
      }
    };

    // 6a. Colliding scalar metadata ('m') against resident meta must reject and preserve resident meta.
    {
      const fs::path dir = d.path / "collide_meta";
      writeInput(dir, "m input.ok 7\nm dialect.version 999\n", {0});
      bool threw = false;
      try {
        m.loadInput(dir.string());
      } catch (const mt::JobFailure&) {
        threw = true;
      }
      assert(threw);
      assert(m.has("dialect.version") && m.meta("dialect.version") == 42.0);
      assert(!m.has("input.ok"));
      assert(m.has("w/resident") && m.f("w/resident") == wBuf);
      assert(g_liveAllocs.size() == baseAllocs);
    }

    // 6b. Colliding scalar metadata ('m') against resident weight tensor must reject and preserve resident weight.
    {
      const fs::path dir = d.path / "collide_meta_weight";
      writeInput(dir, "m w/resident 1\n", {0});
      bool threw = false;
      try {
        m.loadInput(dir.string());
      } catch (const mt::JobFailure&) {
        threw = true;
      }
      assert(threw);
      assert(m.has("w/resident") && m.f("w/resident") == wBuf);
      assert(m.meta("w/resident", -1.0) == -1.0);
      assert(g_liveAllocs.size() == baseAllocs);
    }

    // 6c. Colliding tensor against resident meta must reject and preserve resident meta.
    {
      const fs::path dir = d.path / "collide_tensor_meta";
      writeInput(dir, "f dialect.version 0 1\n", {0x3f800000u});
      bool threw = false;
      try {
        m.loadInput(dir.string());
      } catch (const mt::JobFailure&) {
        threw = true;
      }
      assert(threw);
      assert(m.has("dialect.version") && m.meta("dialect.version") == 42.0);
      bool missingTensor = false;
      try {
        (void)m.f("dialect.version");
      } catch (const FatalDie&) {
        missingTensor = true;
      }
      assert(missingTensor);
      assert(g_liveAllocs.size() == baseAllocs);
    }

    // 6d. Truncated model.bin relative to index rolls back cleanly.
    {
      const fs::path dir = d.path / "truncated_bin";
      writeInput(dir, "m meta/a 1\nf feat/x 0 4\n", {0x3f800000u, 0x40000000u});
      bool threw = false;
      try {
        m.loadInput(dir.string());
      } catch (const mt::JobFailure&) {
        threw = true;
      }
      assert(threw);
      assert(!m.has("meta/a") && !m.has("feat/x"));
      assert(m.meta("dialect.version") == 42.0 && m.f("w/resident") == wBuf);
      assert(g_liveAllocs.size() == baseAllocs);
    }

    // 6e. Malformed scalar line, malformed tensor line, unknown record kind, and duplicate input meta all fail via failJob and roll back.
    for (const auto& [tag, idx] : std::vector<std::pair<const char*, const char*>>{
             {"bad_scalar", "m ok 1\nm broken notanumber\n"},
             {"bad_tensor", "m ok 1\nf broken 0\n"},
             {"bad_kind", "m ok 1\nz mystery 0 1\n"},
             {"dup_input_meta", "m ok 1\nm ok 2\n"},
         }) {
      const fs::path dir = d.path / tag;
      writeInput(dir, idx, {0x3f800000u});
      bool threw = false;
      try {
        m.loadInput(dir.string());
      } catch (const mt::JobFailure&) {
        threw = true;
      }
      assert(threw);
      assert(!m.has("ok"));
      assert(m.meta("dialect.version") == 42.0 && m.f("w/resident") == wBuf);
      assert(g_liveAllocs.size() == baseAllocs);
    }

    // 6f. Valid input load, on-demand f16 conversion, wrong-type access via failJob vs die on weight,
    //     and unloadInput preserving resident weights/meta with zero leaked allocations.
    {
      const fs::path dir = d.path / "valid";
      std::vector<uint32_t> words(4, 0);
      const float fvals[2] = {1.25f, 2.5f};
      const int ivals[2] = {10, 20};
      std::memcpy(&words[0], fvals, sizeof fvals);
      std::memcpy(&words[2], ivals, sizeof ivals);
      writeInput(dir, "m meta/tokens 2\nf feat/f 0 2\ni feat/i 2 2\n", words);
      m.loadInput(dir.string());
      assert(m.meta("meta/tokens") == 2.0);
      assert(m.f("feat/f")[0] == 1.25f && m.f("feat/f")[1] == 2.5f);
      assert(m.i("feat/i")[0] == 10 && m.i("feat/i")[1] == 20);
      // Trigger on-demand f16 allocation on an input tensor to verify unloadInput releases it.
      const half* fh = m.h("feat/f");
      assert(fh != nullptr);
      assert(g_liveAllocs.size() == baseAllocs + 2);

      bool threwInputType = false;
      try {
        (void)m.f("feat/i");
      } catch (const mt::JobFailure&) {
        threwInputType = true;
      }
      assert(threwInputType);

      bool threwInputDim = false;
      try {
        (void)m.dim("feat/f", 3);
      } catch (const mt::JobFailure&) {
        threwInputDim = true;
      }
      assert(threwInputDim);

      bool hitWeightDie = false;
      try {
        (void)m.i("w/resident");
      } catch (const FatalDie&) {
        hitWeightDie = true;
      }
      assert(hitWeightDie);

      m.unloadInput();
      assert(!m.has("meta/tokens") && !m.has("feat/f") && !m.has("feat/i"));
      assert(m.has("dialect.version") && m.meta("dialect.version") == 42.0);
      assert(m.has("w/resident") && m.f("w/resident") == wBuf);
      assert(g_liveAllocs.size() == baseAllocs);
    }

    m.retire("w/resident");
    m.compact();
    assert(g_liveAllocs.empty());
  }

  printf("serve_job_isolation_test: PASS\n");
  return 0;
}
