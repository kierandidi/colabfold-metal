// Host ASan/UBSan test for Model::loadInput bounds/overflow checks, strict metadata parsing,
// and atomic rollback on failure.
#include "model.h"
#include <cassert>
#include <climits>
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
struct DieError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
std::set<const void*> g_liveAllocs;
}  // namespace

namespace mt {
void die(const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  throw DieError(buf);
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
void* host(const void* p) { return const_cast<void*>(p); }
void sync() {}
void copy(void* dst, const void* src, size_t bytes) { if (bytes) std::memcpy(dst, src, bytes); }
void upload(void* dst, const void* src, size_t bytes) { if (bytes) std::memcpy(dst, src, bytes); }
void download(void* dst, const void* src, size_t bytes) { if (bytes) std::memcpy(dst, src, bytes); }
void toHalf(const float*, half*, size_t) {}
void toFloat(const half*, float*, size_t) {}
void* mapFile(const std::string&, size_t*) { return nullptr; }
void unmapFile(void*) {}
void decodeBlob(const void*, const DecodeEntry*, size_t) {}
Grid grid1d(size_t n, uint32_t) { return {(uint32_t)n, 1, 1}; }
void dispatch(const char*, const void*, size_t, Grid, uint32_t, size_t, const char*) {}
}  // namespace mt

namespace {
namespace fs = std::filesystem;

struct TempDir {
  fs::path path;
  explicit TempDir(const char* tag) {
    path = fs::temp_directory_path() / (std::string("cf_metal_model_test_") + tag + "_" + std::to_string(std::rand()));
    fs::create_directories(path);
  }
  ~TempDir() { fs::remove_all(path); }
  void writeIdx(const std::string& content) const {
    std::ofstream out(path / "model.idx", std::ios::binary);
    out << content;
  }
  void writeBin(size_t nWords) const {
    std::vector<float> words(nWords, 1.5f);
    std::ofstream out(path / "model.bin", std::ios::binary);
    if (!words.empty()) out.write(reinterpret_cast<const char*>(words.data()), (std::streamsize)(words.size() * 4));
  }
};

void expectLoadFailsAndRollsBack(mt::Model& m, const fs::path& dir, const char* label) {
  const size_t allocsBefore = g_liveAllocs.size();
  bool threw = false;
  try {
    m.loadInput(dir.string());
  } catch (const DieError&) {
    threw = true;
  }
  if (!threw) {
    fprintf(stderr, "FAIL [%s]: expected loadInput to fail\n", label);
    std::abort();
  }
  if (g_liveAllocs.size() != allocsBefore) {
    fprintf(stderr, "FAIL [%s]: leaked %zu allocations on failed loadInput\n",
            label, g_liveAllocs.size() - allocsBefore);
    std::abort();
  }
  if (m.has("ok_before_bad") || m.has("meta_before_bad")) {
    fprintf(stderr, "FAIL [%s]: partial loadInput state was not rolled back\n", label);
    std::abort();
  }
}
}  // namespace

int main() {
  mt::Model m;

  // 1. Valid input (including 't' float records emitted by cpp/featurise/entries.h) loads and unloads cleanly.
  {
    TempDir d("valid");
    d.writeBin(12);
    d.writeIdx("m meta/steps 4\n\nf a 0 4\ni b 4 4\nt c 8 4\n");
    m.loadInput(d.path.string());
    assert(m.has("meta/steps") && m.meta("meta/steps") == 4.0);
    assert(m.metaRawToken("meta/steps") && *m.metaRawToken("meta/steps") == "4");
    assert(m.has("a") && m.len("a") == 4);
    assert(m.has("b") && m.len("b") == 4);
    assert(m.has("c") && m.len("c") == 4 && m.f("c") != nullptr);
    m.unloadInput();
    assert(!m.has("meta/steps") && !m.metaRawToken("meta/steps") && !m.has("a") && !m.has("b") && !m.has("c"));
    assert(g_liveAllocs.empty());
  }

  // 1b. Out-of-bounds 't' float record must be rejected and rolled back identically to 'f'.
  {
    TempDir d("truncated_t");
    d.writeBin(2);
    d.writeIdx("m meta_before_bad 1\nt ok_before_bad 0 2\nt bad 1 2\n");
    expectLoadFailsAndRollsBack(m, d.path, "truncated_t_bin");
  }

  // 2. Wrap-around overflow in (off + n) * 4 > bytes must be rejected and rolled back.
  {
    TempDir d("overflow");
    d.writeBin(4);
    const size_t wrapOff = (SIZE_MAX / 4) + 1;
    d.writeIdx("m meta_before_bad 1\nf ok_before_bad 0 2\nf bad " + std::to_string(wrapOff) + " 1\n");
    expectLoadFailsAndRollsBack(m, d.path, "offset_mul4_wrap");
  }

  // 3. off + n uint64 addition wrap-around must be rejected and rolled back.
  {
    TempDir d("add_overflow");
    d.writeBin(4);
    d.writeIdx("m meta_before_bad 1\nf ok_before_bad 0 2\nf bad " + std::to_string(SIZE_MAX) + " 2\n");
    expectLoadFailsAndRollsBack(m, d.path, "off_plus_n_wrap");
  }

  // 4. Truncated model.bin (out-of-bounds without overflow) rolls back cleanly.
  {
    TempDir d("truncated");
    d.writeBin(2);
    d.writeIdx("m meta_before_bad 1\nf ok_before_bad 0 2\nf bad 1 2\n");
    expectLoadFailsAndRollsBack(m, d.path, "truncated_bin");
  }

  // 5. Trailing garbage in metadata token ("1x") must be rejected and rolled back.
  {
    TempDir d("meta_garbage");
    d.writeBin(2);
    d.writeIdx("m meta_before_bad 1\nf ok_before_bad 0 2\nm meta/bad 1x\n");
    expectLoadFailsAndRollsBack(m, d.path, "meta_trailing_garbage");
  }

  // 6. Extra token on metadata line must be rejected and rolled back.
  {
    TempDir d("meta_extra");
    d.writeBin(2);
    d.writeIdx("m meta_before_bad 1\nm meta/bad 1 2\n");
    expectLoadFailsAndRollsBack(m, d.path, "meta_extra_token");
  }

  // 7. Malformed multi-character record kind ("mmeta/x") must be rejected and rolled back.
  {
    TempDir d("bad_kind");
    d.writeBin(2);
    d.writeIdx("m meta_before_bad 1\nmmeta/x 4\n");
    expectLoadFailsAndRollsBack(m, d.path, "multi_char_kind");
  }

  // 8. Unknown record kind ('x') must be rejected and rolled back.
  {
    TempDir d("unknown_kind");
    d.writeBin(2);
    d.writeIdx("m meta_before_bad 1\nx bad 0 1\n");
    expectLoadFailsAndRollsBack(m, d.path, "unknown_kind");
  }

  // 9. Duplicate tensor name must be rejected and rolled back.
  {
    TempDir d("duplicate");
    d.writeBin(4);
    d.writeIdx("m meta_before_bad 1\nf ok_before_bad 0 2\nf ok_before_bad 2 2\n");
    expectLoadFailsAndRollsBack(m, d.path, "duplicate_tensor");
  }

  printf("model_load_safety_test: PASS\n");
  return 0;
}
