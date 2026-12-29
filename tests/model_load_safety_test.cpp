// Host ASan/UBSan test for Model::loadInput bounds/overflow checks, strict metadata parsing,
// and atomic rollback on failure.
#include "model.h"
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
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
  if (m.has("ok_before_bad") || m.has("meta_before_bad") ||
      m.metaRawToken("meta_before_bad") != nullptr || m.metaRawToken("meta_text_before_bad") != nullptr) {
    fprintf(stderr, "FAIL [%s]: partial loadInput state was not rolled back\n", label);
    std::abort();
  }
}

void expectMetaMissing(const mt::Model& m, const std::string& key, const char* label) {
  bool threw = false;
  try {
    (void)m.meta(key);
  } catch (const DieError&) {
    threw = true;
  }
  if (!threw) {
    fprintf(stderr, "FAIL [%s]: expected meta(%s) to fail\n", label, key.c_str());
    std::abort();
  }
}
}  // namespace

int main() {
  mt::Model m;

  // 1. Valid input (including 't' float records, empty 't' at EOF, and jsNumber specials) loads and unloads cleanly.
  {
    TempDir d("valid");
    d.writeBin(12);
    d.writeIdx("m meta/steps 4\nm meta/nan NaN\nm meta/inf Infinity\nm meta/ninf -Infinity\n\n"
               "f a 0 4\ni b 4 4\nt c 8 4\nt empty_end 12 0\n");
    m.loadInput(d.path.string());
    assert(m.has("meta/steps") && m.meta("meta/steps") == 4.0);
    assert(m.metaRawToken("meta/steps") && *m.metaRawToken("meta/steps") == "4");
    assert(m.has("meta/nan") && std::isnan(m.meta("meta/nan")));
    assert(m.has("meta/inf") && std::isinf(m.meta("meta/inf")) && m.meta("meta/inf") > 0);
    assert(m.has("meta/ninf") && std::isinf(m.meta("meta/ninf")) && m.meta("meta/ninf") < 0);
    assert(m.has("a") && m.len("a") == 4);
    assert(m.has("b") && m.len("b") == 4);
    assert(m.has("c") && m.len("c") == 4 && m.f("c") != nullptr);
    assert(m.has("empty_end") && m.len("empty_end") == 0 && m.f("empty_end") != nullptr);
    m.unloadInput();
    assert(!m.has("meta/steps") && !m.metaRawToken("meta/steps") && !m.has("a") && !m.has("b") &&
           !m.has("c") && !m.has("empty_end"));
    assert(g_liveAllocs.empty());
  }

  // 1a. Non-numeric metadata (such as af2-featurise's `m meta/model model_1_ptm`) is stored in metaRaw
  // without populating metaV, swaps cleanly in lockstep with metaV across all swapPrefix combinations,
  // and unloads cleanly (both after paired swaps and after an odd swap).
  {
    TempDir d("meta_text");
    d.writeBin(8);
    d.writeIdx("m meta/model model_1_ptm\nm meta/tokens 64\n"
               "m batch.both_num 1.5\nm sbatch.both_num 2.5\n"
               "m batch.both_txt alpha\nm sbatch.both_txt beta\n"
               "m batch.txt_num text_only\nm sbatch.txt_num 7\n"
               "m batch.tag 7\nm sbatch.tag text_only\n"
               "m sbatch.only_txt model_2_ptm\nm sbatch.only_num 42\n"
               "m batch.stay_txt keep_txt\nm batch.stay_num 9\n"
               "t a 0 4\nt sbatch.only_t 4 4\n");
    m.loadInput(d.path.string());
    assert(!m.has("meta/model"));
    assert(m.meta("meta/model", -1.0) == -1.0);
    expectMetaMissing(m, "meta/model", "non_numeric_meta");
    assert(m.metaRawToken("meta/model") && *m.metaRawToken("meta/model") == "model_1_ptm");
    assert(m.has("meta/tokens") && m.meta("meta/tokens") == 64.0);

    auto assertInitialState = [&]() {
      // both numeric
      assert(m.has("batch.both_num") && m.meta("batch.both_num") == 1.5);
      assert(m.metaRawToken("batch.both_num") && *m.metaRawToken("batch.both_num") == "1.5");
      assert(m.has("sbatch.both_num") && m.meta("sbatch.both_num") == 2.5);
      assert(m.metaRawToken("sbatch.both_num") && *m.metaRawToken("sbatch.both_num") == "2.5");
      // both non-numeric
      assert(!m.has("batch.both_txt") && !m.has("sbatch.both_txt"));
      assert(m.metaRawToken("batch.both_txt") && *m.metaRawToken("batch.both_txt") == "alpha");
      assert(m.metaRawToken("sbatch.both_txt") && *m.metaRawToken("sbatch.both_txt") == "beta");
      // batch. text + sbatch. numeric
      assert(!m.has("batch.txt_num"));
      assert(m.metaRawToken("batch.txt_num") && *m.metaRawToken("batch.txt_num") == "text_only");
      assert(m.has("sbatch.txt_num") && m.meta("sbatch.txt_num") == 7.0);
      assert(m.metaRawToken("sbatch.txt_num") && *m.metaRawToken("sbatch.txt_num") == "7");
      // batch. numeric + sbatch. text
      assert(m.has("batch.tag") && m.meta("batch.tag") == 7.0);
      assert(m.metaRawToken("batch.tag") && *m.metaRawToken("batch.tag") == "7");
      assert(!m.has("sbatch.tag"));
      expectMetaMissing(m, "sbatch.tag", "sbatch_tag_initial");
      assert(m.metaRawToken("sbatch.tag") && *m.metaRawToken("sbatch.tag") == "text_only");
      // sbatch. present + batch. absent (non-numeric, numeric, and tensor)
      assert(!m.has("batch.only_txt") && !m.metaRawToken("batch.only_txt"));
      assert(!m.has("sbatch.only_txt") && m.metaRawToken("sbatch.only_txt") &&
             *m.metaRawToken("sbatch.only_txt") == "model_2_ptm");
      assert(!m.has("batch.only_num") && !m.metaRawToken("batch.only_num"));
      assert(m.has("sbatch.only_num") && m.meta("sbatch.only_num") == 42.0);
      assert(m.metaRawToken("sbatch.only_num") && *m.metaRawToken("sbatch.only_num") == "42");
      assert(!m.has("batch.only_t") && m.has("sbatch.only_t"));
      // batch. present + sbatch. absent (untouched)
      assert(!m.has("batch.stay_txt") && m.metaRawToken("batch.stay_txt") &&
             *m.metaRawToken("batch.stay_txt") == "keep_txt");
      assert(!m.has("sbatch.stay_txt") && !m.metaRawToken("sbatch.stay_txt"));
      assert(m.has("batch.stay_num") && m.meta("batch.stay_num") == 9.0);
      assert(m.metaRawToken("batch.stay_num") && *m.metaRawToken("batch.stay_num") == "9");
      assert(!m.has("sbatch.stay_num") && !m.metaRawToken("sbatch.stay_num"));
      assert(m.swapMovedT.empty() && m.swapMovedM.empty());
    };

    auto assertSwappedState = [&]() {
      // both numeric
      assert(m.has("batch.both_num") && m.meta("batch.both_num") == 2.5);
      assert(m.metaRawToken("batch.both_num") && *m.metaRawToken("batch.both_num") == "2.5");
      assert(m.has("sbatch.both_num") && m.meta("sbatch.both_num") == 1.5);
      assert(m.metaRawToken("sbatch.both_num") && *m.metaRawToken("sbatch.both_num") == "1.5");
      // both non-numeric
      assert(!m.has("batch.both_txt") && !m.has("sbatch.both_txt"));
      assert(m.metaRawToken("batch.both_txt") && *m.metaRawToken("batch.both_txt") == "beta");
      assert(m.metaRawToken("sbatch.both_txt") && *m.metaRawToken("sbatch.both_txt") == "alpha");
      // batch. text + sbatch. numeric -> swapped
      assert(m.has("batch.txt_num") && m.meta("batch.txt_num") == 7.0);
      assert(m.metaRawToken("batch.txt_num") && *m.metaRawToken("batch.txt_num") == "7");
      assert(!m.has("sbatch.txt_num"));
      expectMetaMissing(m, "sbatch.txt_num", "sbatch_txt_num_swapped");
      assert(m.metaRawToken("sbatch.txt_num") && *m.metaRawToken("sbatch.txt_num") == "text_only");
      // batch. numeric + sbatch. text -> swapped in lockstep (metaV moved off batch.tag to sbatch.tag)
      assert(!m.has("batch.tag"));
      expectMetaMissing(m, "batch.tag", "batch_tag_swapped");
      assert(m.metaRawToken("batch.tag") && *m.metaRawToken("batch.tag") == "text_only");
      assert(m.has("sbatch.tag") && m.meta("sbatch.tag") == 7.0);
      assert(m.metaRawToken("sbatch.tag") && *m.metaRawToken("sbatch.tag") == "7");
      // sbatch. present + batch. absent -> moved to batch.
      assert(!m.has("batch.only_txt") && m.metaRawToken("batch.only_txt") &&
             *m.metaRawToken("batch.only_txt") == "model_2_ptm");
      assert(!m.has("sbatch.only_txt") && !m.metaRawToken("sbatch.only_txt"));
      assert(m.has("batch.only_num") && m.meta("batch.only_num") == 42.0);
      assert(m.metaRawToken("batch.only_num") && *m.metaRawToken("batch.only_num") == "42");
      assert(!m.has("sbatch.only_num") && !m.metaRawToken("sbatch.only_num"));
      assert(m.has("batch.only_t") && !m.has("sbatch.only_t"));
      // batch. present + sbatch. absent -> untouched
      assert(!m.has("batch.stay_txt") && m.metaRawToken("batch.stay_txt") &&
             *m.metaRawToken("batch.stay_txt") == "keep_txt");
      assert(!m.has("sbatch.stay_txt") && !m.metaRawToken("sbatch.stay_txt"));
      assert(m.has("batch.stay_num") && m.meta("batch.stay_num") == 9.0);
      assert(m.metaRawToken("batch.stay_num") && *m.metaRawToken("batch.stay_num") == "9");
      assert(!m.has("sbatch.stay_num") && !m.metaRawToken("sbatch.stay_num"));
    };

    assertInitialState();
    m.swapPrefix("batch.", "sbatch.");
    assertSwappedState();
    m.swapPrefix("batch.", "sbatch.");
    assertInitialState();

    // Paired swap + unloadInput removes all metadata and tensors cleanly.
    m.unloadInput();
    for (const char* k : {"meta/model", "meta/tokens",
                          "batch.both_num", "sbatch.both_num",
                          "batch.both_txt", "sbatch.both_txt",
                          "batch.txt_num", "sbatch.txt_num",
                          "batch.tag", "sbatch.tag",
                          "batch.only_txt", "sbatch.only_txt",
                          "batch.only_num", "sbatch.only_num",
                          "batch.stay_txt", "sbatch.stay_txt",
                          "batch.stay_num", "sbatch.stay_num",
                          "batch.only_t", "sbatch.only_t", "a"}) {
      assert(!m.has(k) && !m.metaRawToken(k));
    }
    assert(m.swapMovedT.empty() && m.swapMovedM.empty() && g_liveAllocs.empty());

    // Unloading while swapped (odd number of swapPrefix calls) also erases moved & swapped entries cleanly.
    m.loadInput(d.path.string());
    m.swapPrefix("batch.", "sbatch.");
    assertSwappedState();
    m.unloadInput();
    for (const char* k : {"meta/model", "meta/tokens",
                          "batch.both_num", "sbatch.both_num",
                          "batch.both_txt", "sbatch.both_txt",
                          "batch.txt_num", "sbatch.txt_num",
                          "batch.tag", "sbatch.tag",
                          "batch.only_txt", "sbatch.only_txt",
                          "batch.only_num", "sbatch.only_num",
                          "batch.stay_txt", "sbatch.stay_txt",
                          "batch.stay_num", "sbatch.stay_num",
                          "batch.only_t", "sbatch.only_t", "a"}) {
      assert(!m.has(k) && !m.metaRawToken(k));
    }
    assert(m.swapMovedT.empty() && m.swapMovedM.empty() && g_liveAllocs.empty());
  }

  // 1a2. Committed (non-rollback) metadata overwrite: numeric -> non-numeric -> numeric
  // must erase stale metaV when overwritten by text and restore metaV when overwritten by a number.
  {
    TempDir d1("meta_commit_num1");
    d1.writeBin(2);
    d1.writeIdx("m meta/dyn 12.5\nf t1 0 2\n");
    m.loadInput(d1.path.string());
    assert(m.has("meta/dyn") && m.meta("meta/dyn") == 12.5);
    assert(m.metaRawToken("meta/dyn") && *m.metaRawToken("meta/dyn") == "12.5");

    TempDir d2("meta_commit_text");
    d2.writeBin(2);
    d2.writeIdx("m meta/dyn model_1_ptm\nf t2 0 2\n");
    m.loadInput(d2.path.string());
    assert(!m.has("meta/dyn"));
    assert(m.meta("meta/dyn", -3.0) == -3.0);
    expectMetaMissing(m, "meta/dyn", "committed_num_to_text");
    assert(m.metaRawToken("meta/dyn") && *m.metaRawToken("meta/dyn") == "model_1_ptm");

    TempDir d3("meta_commit_num2");
    d3.writeBin(2);
    d3.writeIdx("m meta/dyn 99.25\nm meta/same_file 5\nm meta/same_file not_a_num\nm meta/same_file 8.5\nf t3 0 2\n");
    m.loadInput(d3.path.string());
    assert(m.has("meta/dyn") && m.meta("meta/dyn") == 99.25);
    assert(m.metaRawToken("meta/dyn") && *m.metaRawToken("meta/dyn") == "99.25");
    assert(m.has("meta/same_file") && m.meta("meta/same_file") == 8.5);
    assert(m.metaRawToken("meta/same_file") && *m.metaRawToken("meta/same_file") == "8.5");

    m.unloadInput();
    assert(!m.has("meta/dyn") && !m.metaRawToken("meta/dyn"));
    assert(!m.has("meta/same_file") && !m.metaRawToken("meta/same_file"));
    assert(!m.has("t1") && !m.has("t2") && !m.has("t3"));
    assert(g_liveAllocs.empty());
  }

  // 1b. Out-of-bounds 't' float record must be rejected and rolled back identically to 'f'.
  {
    TempDir d("truncated_t");
    d.writeBin(2);
    d.writeIdx("m meta_before_bad 1\nm meta_text_before_bad model_1_ptm\nt ok_before_bad 0 2\nt bad 1 2\n");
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

  // 5. Trailing garbage in a metadata token ("1x") is never truncated to a numeric value:
  // parseMetaValueFromStream rejects it (for weight walks), and loadInput keeps it only in metaRaw.
  {
    std::istringstream ss("1x");
    std::string raw;
    double v = 0.0;
    assert(!mt::parseMetaValueFromStream(ss, raw, v));

    TempDir d("meta_garbage");
    d.writeBin(2);
    d.writeIdx("m meta/bad 1x\nf ok 0 2\n");
    m.loadInput(d.path.string());
    assert(!m.has("meta/bad"));
    expectMetaMissing(m, "meta/bad", "meta_trailing_garbage");
    assert(m.metaRawToken("meta/bad") && *m.metaRawToken("meta/bad") == "1x");
    m.unloadInput();
    assert(!m.metaRawToken("meta/bad") && g_liveAllocs.empty());
  }

  // 5b. Missing/blank metadata value (`m meta/model` with no value token) must still be rejected and rolled back.
  {
    TempDir d("meta_missing_val");
    d.writeBin(2);
    d.writeIdx("m meta_before_bad 1\nm meta_text_before_bad model_1_ptm\nf ok_before_bad 0 2\nm meta/model   \n");
    expectLoadFailsAndRollsBack(m, d.path, "meta_missing_value");
  }

  // 5c. Rollback restores prior numeric and non-numeric metadata cleanly when a later line fails.
  {
    TempDir d1("meta_base");
    d1.writeBin(2);
    d1.writeIdx("m meta/num 3.5\nm meta/model model_1_ptm\nf base 0 2\n");
    m.loadInput(d1.path.string());

    TempDir d2("meta_overwrite_fail");
    d2.writeBin(2);
    d2.writeIdx("m meta/num now_text\nm meta/model 99\nm meta/added_text foo\nx bad 0 1\n");
    expectLoadFailsAndRollsBack(m, d2.path, "meta_overwrite_rollback");

    assert(m.has("meta/num") && m.meta("meta/num") == 3.5);
    assert(m.metaRawToken("meta/num") && *m.metaRawToken("meta/num") == "3.5");
    assert(!m.has("meta/model"));
    assert(m.metaRawToken("meta/model") && *m.metaRawToken("meta/model") == "model_1_ptm");
    assert(!m.metaRawToken("meta/added_text"));
    m.unloadInput();
    assert(g_liveAllocs.empty());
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
