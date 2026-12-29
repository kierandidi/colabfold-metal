// A model's weights and an input, by name: af3-any-model's blobs (<model>.bin.zst) decoded on the device, and a
// featurised input directory (model.idx / model.bin, cpp/featurise's). One namespace for both - the weights under the
// names a weight walk gives them ("f/...", "c/..."), the input's as they are named, metadata as "meta/<key>".
#pragma once
#include "core.h"
#include <cctype>
#include <cstdlib>
#include <functional>
#include <istream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace mt {

// Strictly parse a `model.idx` metadata value token (rejecting trailing garbage such as "1x").
inline bool parseMetaDouble(const std::string& raw, double& out) {
  if (raw.empty() || std::isspace((unsigned char)raw[0])) return false;
  char* end = nullptr;
  const double v = std::strtod(raw.c_str(), &end);
  if (end != raw.c_str() + raw.size()) return false;
  out = v;
  return true;
}

// Parse the leading `<kind> <name>` header of a `model.idx` or weight-walk line.
// Returns 0 for blank lines, 1 for a valid single-char kind token + name, and -1 for
// malformed lines (e.g. multi-char kind "mmeta/steps" or bare "m" without a name).
inline int parseRecordHeader(std::istream& ls, char& kind, std::string& name) {
  std::string kindTok;
  if (!(ls >> kindTok)) return 0;
  if (kindTok.size() != 1u || !(ls >> name)) return -1;
  kind = kindTok[0];
  return 1;
}

// Parse the single value token of a `m <name> <val>` metadata line, rejecting missing or extra tokens.
inline bool parseMetaTokenFromStream(std::istream& ls, std::string& raw) {
  std::string extra;
  return static_cast<bool>(ls >> raw) && !(ls >> extra);
}

// Parse a strictly numeric `m <name> <val>` metadata line (used by weight walks).
inline bool parseMetaValueFromStream(std::istream& ls, std::string& raw, double& out) {
  return parseMetaTokenFromStream(ls, raw) && parseMetaDouble(raw, out);
}

// Overflow-free bounds check for a 32-bit-word tensor slice [off, off + n) inside `bytes`.
inline bool checkedWordRange(size_t off, size_t n, size_t bytes) {
  const size_t maxWords = bytes / 4;
  return n <= maxWords && off <= maxWords - n;
}
struct Tensor {
  float* f32 = nullptr; half* f16 = nullptr; int* i32 = nullptr;
  std::vector<int64_t> shape;
  size_t n = 0;
  int segment = -1;
  bool madeF32 = false;      // (a float32 copy made on demand from the float16 tensor)
  bool owned = false;        // (its own allocation: given back when it is retired)
};
class Model {
 public:
  // a blob through a WEIGHT WALK (cpp/featurise's af2_weights.h / af3_weights.h, the ports' own): the port's tensors as
  // `lines` describe them - `b` a slice of a record, `z` zeros, `c`/`I` literal values, `p` gathered parts (a strided
  // view, a product, integers, ones), `m` metadata; asHalf(name, elements): that tensor as float16, else float32
  // `own(name)`: a tensor given an allocation of its own - one the port will read only through a derived form, so
  // retire() can give its bytes back at once
  void loadBundleWalk(const std::string& dir, const std::vector<std::string>& lines,
                      const std::function<bool(const std::string&, size_t)>& asHalf = nullptr,
                      const std::function<bool(const std::string&)>& own = nullptr);
  // an af3-any-model blob under `prefix/`, its int8 matrices under `residentPrefix` kept RESIDENT as their codes - read
  // where they lie in the mapped shards, never decoded whole (ESM2 3B: 2.7 GB of codes, 5.4 as float16) - and every
  // other tensor decoded to float32, its shape as `<name>#r`, `<name>#k` metadata
  void loadBlobResident(const std::string& dir, const std::string& prefix, const std::string& residentPrefix);
  struct Int8Matrix { const uchar* codes; const uchar* scales; size_t rows; int cols, rowBlocks; };   // (scales: float32,
  bool hasInt8(const std::string& name) const { return int8s.count(name) > 0; }                         //  any alignment)
  const Int8Matrix& int8(const std::string& name) const;
  // the one <model>[.fp16|.int8].bin.zst a weights directory holds (refused, naming why, when it holds none or several)
  static std::string blobPath(const std::string& dir);
  // the records a blob holds, by name and shape: what a walk is worked out from
  // forWalk: and `__meta__/__convention__` (shape {1}) where a blob's record is 3 or more, which af3_weights.h's chai-1 walk reads
  static std::map<std::string, std::vector<long long>> bundleShapes(const std::string& dir, bool forWalk = false);
  // an input directory; unloadInput() forgets it
  void loadInput(const std::string& dir);
  void unloadInput();
  // which input is loaded: a new number every loadInput, never reused. A cache built from one job's input is keyed on
  // this, never on the input's host address - the next job of the same size can be handed the same buffer back
  uint64_t inputGeneration() const { return inputGen; }

  bool has(const std::string& name) const { return t.count(name) || metaV.count(name); }
  double meta(const std::string& name) const;
  double meta(const std::string& name, double fallback) const { auto it = metaV.find(name); return it == metaV.end() ? fallback : it->second; }
  const std::string* metaRawToken(const std::string& name) const {
    auto it = metaRaw.find(name);
    return it == metaRaw.end() ? nullptr : &it->second;
  }
  // a tensor as float32 / float16 (made from the other once and kept), an input's integers
  const float* f(const std::string& name);
  const half* h(const std::string& name);
  const int* i(const std::string& name);
  size_t len(const std::string& name) const { return at(name).n; }
  int64_t dim(const std::string& name, int k) const;
  int rank(const std::string& name) const { return (int)at(name).shape.size(); }
  // the bytes on the host (after the work that wrote them): a float32 tensor, an input's integers
  const float* hostF(const std::string& name);
  const int* hostI(const std::string& name);
  // a weight derived from others (an interleaving, a concatenation): built once by `make` into n elements
  template <class T> T* derived(const std::string& key, size_t n, const std::function<void(T*)>& make) {
    auto it = derivedW.find(key);
    if (it != derivedW.end()) return (T*)it->second;
    T* p = allocT<T>(n);
    make(p);
    derivedW[key] = p;
    return p;
  }
  // a weight read only through a form derived from it (an interleaving, a concatenation): retired - its bytes given back
  // at once where it has its own allocation, at the next compact() where it shares one; reading it after is an error
  // that names it (its name, length and shape are kept)
  void retire(const std::string& name);
  void compact();
  // every entry `from<k>` exchanged with `to<k>` (moved where there is no `to<k>`): one batch put in place of another
  // (OpenDDE's structural tokens: sbatch.* for batch.* and back)
  void swapPrefix(const std::string& to, const std::string& from);
  std::set<std::string> swapMovedT, swapMovedM;     // (what the last swapPrefix moved for want of a `to<k>`: put back by the next)
  // the float32 copies of half tensors made on demand: dropped (a stage that read them is done)
  void dropFloatCopies(const std::string& prefix);
  // the weights whose names `want` picks and whose every element is exactly zero (a NaN is not zero): read on the host
  // after one sync, from the float32 tensor where there is one, else the float16 (a retired tensor is never zero)
  std::vector<std::string> allZero(const std::function<bool(const std::string&)>& want);
  size_t weightBytes() const { return weightHeld; }
  size_t bundleWeightBytes(const std::string& prefix) const;     // the share of it under one prefix

 private:
  const Tensor& at(const std::string& name) const;
  std::map<std::string, Tensor> t;
  struct Block { char* base = nullptr; size_t bytes = 0; };
  std::vector<Block> blocks;            // a weight walk's allocations, which compact() rebuilds without retired tensors
  std::map<std::string, Int8Matrix> int8s;
  std::vector<void*> residentMaps;      // (the shards the resident matrices are read from, mapped for the process)
  std::set<std::string> retired;
  std::map<std::string, double> metaV;
  std::map<std::string, std::string> metaRaw;
  std::map<std::string, void*> derivedW;
  std::vector<void*> inputBuffers;
  std::vector<std::string> inputNames;
  std::string swapTo, swapFrom;
  uint64_t inputGen = 0;
  size_t weightHeld = 0;
};
extern Model M;

// a file mapped into a no-copy shared buffer the GPU reads (core.mm): its device address, and its release
void* mapFile(const std::string& path, size_t* bytes);
void unmapFile(void* p);
}  // namespace mt
