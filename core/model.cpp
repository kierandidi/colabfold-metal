// core/model.h: bundles decoded on the device straight from their mapped shards, an input directory read into
// one buffer.
#include "model.h"
#include "json.h"
#include <set>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <sstream>
#include <iterator>

namespace mt {
Model M;

const Tensor& Model::at(const std::string& name) const {
  auto it = t.find(name);
  if (it == t.end()) die("no tensor %s", name.c_str());
  return it->second;
}
void Model::retire(const std::string& name) {
  auto it = t.find(name);
  if (it == t.end() || retired.count(name)) return;
  retired.insert(name);
  Tensor& x = it->second;
  if (!x.owned) return;
  for (const void* p : {(const void*)x.f16, (const void*)x.f32}) if (p) release(p);   // (its own, and any conversion)
  weightHeld -= x.n * (x.f16 && !x.madeF32 ? 2 : 4);
  x.f16 = nullptr; x.f32 = nullptr; x.i32 = nullptr; x.madeF32 = false;
}
// The walk's allocations rebuilt without the retired tensors (the live ones copied over in stream order, the old
// allocations given back once the work issued so far is done), and every retired tensor's own copies released
void Model::compact() {
  if (retired.empty()) return;
  auto inBlock = [&](const void* p, const Block& b) { return (const char*)p >= b.base && (const char*)p < b.base + b.bytes; };
  // a retired tensor's own copies (an on-demand conversion: its own allocation), before the blocks are rebuilt
  for (auto& name : retired) {
    auto it = t.find(name);
    if (it == t.end()) continue;
    Tensor& x = it->second;
    if (x.owned) continue;
    for (const void* p : {(const void*)x.f16, (const void*)x.f32}) {
      if (!p) continue;
      bool owned = false;
      for (auto& b : blocks) owned |= inBlock(p, b);
      if (!owned) release(p);       // (an on-demand conversion: its own allocation)
    }
  }
  for (auto& b : blocks) {
    bool dead = false;      // (a block holding nothing retired is left where it is)
    for (auto& name : retired) {
      const Tensor& x = t.at(name);
      for (const void* p : {(const void*)x.f16, (const void*)x.f32, (const void*)x.i32}) dead |= p && inBlock(p, b);
    }
    if (!dead) continue;
    struct Live { Tensor* x; const char* from; size_t bytes; };
    std::vector<Live> live;
    size_t bytes = 0;
    for (auto& [name, x] : t) {
      const void* p = x.f16 ? (const void*)x.f16 : x.f32 ? (const void*)x.f32 : (const void*)x.i32;
      if (x.f16 && x.f32) p = inBlock(x.f16, b) ? (const void*)x.f16 : (const void*)x.f32;
      if (!p || !inBlock(p, b) || retired.count(name)) continue;
      size_t n = x.n * (p == (const void*)x.f16 ? 2 : 4);
      bytes = (bytes + 31) / 32 * 32;
      live.push_back({&x, (const char*)p, n});
      bytes += n;
    }
    char* base = bytes ? (char*)alloc(bytes) : nullptr;
    size_t at = 0;
    for (auto& l : live) {
      at = (at + 31) / 32 * 32;
      copy(base + at, l.from, l.bytes);
      if ((const void*)l.from == (const void*)l.x->f16) l.x->f16 = (half*)(base + at);
      else { if (l.x->i32 == (const int*)l.from) l.x->i32 = (int*)(base + at); if (l.x->f32 == (const float*)l.from) l.x->f32 = (float*)(base + at); }
      at += l.bytes;
    }
    weightHeld -= b.bytes; weightHeld += bytes;
    release(b.base);
    b = {base, bytes};
  }
  for (auto& name : retired) {
    auto it = t.find(name);
    if (it == t.end()) continue;
    Tensor& x = it->second;
    x.f16 = nullptr; x.f32 = nullptr; x.i32 = nullptr; x.madeF32 = false;      // (its name, length and shape kept)
  }
}
double Model::meta(const std::string& name) const {
  auto it = metaV.find(name);
  if (it == metaV.end()) die("no metadata %s", name.c_str());
  return it->second;
}
int64_t Model::dim(const std::string& name, int k) const {
  const Tensor& x = at(name);
  if (k < 0) k += (int)x.shape.size();
  if (k < 0 || k >= (int)x.shape.size()) die("%s has no dimension %d", name.c_str(), k);
  return x.shape[k];
}
static void dieRetired(const std::string& name) { die("%s was retired once its derived form was built, and is read again", name.c_str()); }
const float* Model::f(const std::string& name) {
  Tensor& x = const_cast<Tensor&>(at(name));
  if (!x.f32 && !x.f16 && !x.i32 && retired.count(name)) dieRetired(name);
  if (x.f32) return x.f32;
  if (!x.f16) die("%s is not a float tensor", name.c_str());
  x.f32 = allocT<float>(x.n);
  x.madeF32 = true;
  toFloat(x.f16, x.f32, x.n);
  return x.f32;
}
const half* Model::h(const std::string& name) {
  Tensor& x = const_cast<Tensor&>(at(name));
  if (!x.f32 && !x.f16 && !x.i32 && retired.count(name)) dieRetired(name);
  if (x.f16) return x.f16;
  if (!x.f32) die("%s is not a float tensor", name.c_str());
  x.f16 = allocT<half>(x.n);
  toHalf(x.f32, x.f16, x.n);
  return x.f16;
}
const int* Model::i(const std::string& name) {
  const Tensor& x = at(name);
  if (!x.i32) die("%s is not an integer tensor", name.c_str());
  return x.i32;
}
const float* Model::hostF(const std::string& name) { const float* p = f(name); sync(); return (const float*)host(p); }
const int* Model::hostI(const std::string& name) { const int* p = i(name); sync(); return (const int*)host(p); }
size_t Model::bundleWeightBytes(const std::string& prefix) const {
  const std::string p = prefix + "/";
  size_t bytes = 0;
  for (auto& [name, v] : t) {
    if (name.compare(0, p.size(), p)) continue;
    auto c = codes.find(name);
    bytes += c != codes.end() ? c->second.bytes : v.n * (v.madeF32 || !v.f32 ? 2 : 4);
  }
  return bytes;
}
void Model::expand(const std::string& name, half* out) {
  auto c = codes.find(name);
  if (c == codes.end()) die("%s is not a resident tensor", name.c_str());
  DecodeEntry e = c->second.e;
  e.dst = (u64)out; e.out16 = 1; e.first = 0; e.flags = 0;
  DecodeEntry* table = uploadNew(&e, 1);
  DecodeArgs a{c->second.raw, table};
  dispatch("lf_decode", &a, sizeof a, Grid{(uint32_t)std::min<size_t>(4096, (e.n + 2047) / 2048), 1, 1}, 256, 0, "resident expand");
  release(table);
}
void Model::unloadBundle(const std::string& prefix) {
  auto it = bundleAllocs.find(prefix);
  auto mp = bundleMaps.find(prefix);
  if (it == bundleAllocs.end() && mp == bundleMaps.end()) die("no bundle %s to unload", prefix.c_str());
  const std::string p = prefix + "/";
  for (auto x = t.begin(); x != t.end();) {
    if (x->first.compare(0, p.size(), p)) { ++x; continue; }
    auto rc = codes.find(x->first);
    if (rc != codes.end()) { residentHeld -= rc->second.bytes; codes.erase(rc); x = t.erase(x); continue; }
    Tensor& v = x->second;
    // a tensor holding both forms holds one conversion made on demand: the float32 one where madeF32 says so, else
    // the float16 one
    if (v.f32 && v.f16) release(v.madeF32 ? (const void*)v.f32 : (const void*)v.f16);
    weightHeld -= v.n * (v.madeF32 || !v.f32 ? 2 : 4);
    x = t.erase(x);
  }
  if (it != bundleAllocs.end()) { for (void* b : it->second) release(b); bundleAllocs.erase(it); }
  if (mp != bundleMaps.end()) { sync(); for (void* m : mp->second) unmapFile(m); bundleMaps.erase(mp); }
  for (auto d = derivedW.begin(); d != derivedW.end();) {
    size_t colon = d->first.find(':');      // (a derived weight's key is "<what>:<the tensor it was made from>")
    if (colon != std::string::npos && !d->first.compare(colon + 1, p.size(), p)) { release(d->second); d = derivedW.erase(d); }
    else ++d;
  }
}
void Model::swapPrefix(const std::string& to, const std::string& from) {
  // 🔴 A MOVE IS UNDONE BY THE NEXT CALL. An entry with no `to<k>` is moved, which leaves no `from<k>` for the call
  // that swaps back to find - so a plain protein's sbatch.bondMatrix (no batch.bondMatrix: no bond) stayed as
  // batch.bondMatrix, a name the job's index never held: unloadInput left it in the table, pointing into a released
  // buffer, and a resident server's next job with a bond died "batch.bondMatrix is in two places". The moved names
  // are kept (swapMoved) and put back first.
  auto swapIn = [&](auto& m, std::set<std::string>& moved) {
    std::set<std::string> back; back.swap(moved);
    for (auto& k : back) {
      auto a = m.find(to + k);
      if (a != m.end() && !m.count(from + k)) { m[from + k] = a->second; m.erase(a); }
    }
    std::vector<std::string> keys;
    for (auto& [name, v] : m)
      if (!name.compare(0, from.size(), from) && !back.count(name.substr(from.size()))) keys.push_back(name.substr(from.size()));
    for (auto& k : keys) {
      auto a = m.find(to + k), b = m.find(from + k);
      if (a == m.end()) { m[to + k] = b->second; m.erase(b); moved.insert(k); }
      else std::swap(a->second, b->second);
    }
  };
  swapIn(t, swapMovedT); swapIn(metaV, swapMovedM);
}
void Model::dropFloatCopies(const std::string& prefix) {
  for (auto& [name, x] : t)
    if (!name.rfind(prefix, 0) && x.madeF32) { release(x.f32); x.f32 = nullptr; x.madeF32 = false; }
}

void Model::loadBundle(const std::string& dir, const std::string& prefix,
                       const std::function<bool(const std::string&, size_t)>& asHalf,
                       const std::function<bool(const std::string&, size_t)>& resident,
                       const std::function<bool(const std::string&)>& swiglu) {
  std::ifstream in(dir + "/manifest.json");
  if (!in) die("no %s/manifest.json", dir.c_str());
  Json m = Json::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
  for (const char* block : {"trunk", "languageModel"})
    if (const Json* b = m.get(block))
      for (auto& [k, v] : b->obj) if (v.t == Json::NUM) metaV["meta/" + k] = v.num;
  const Json* tensors = m.get("tensors");
  if (!tensors) die("%s/manifest.json has no tensors", dir.c_str());
  // every tensor's destination: one float32 and one float16 allocation for the bundle, each tensor 16-byte aligned
  struct Rec { std::string name; DecodeEntry e; std::string file; bool out16, resident = false; };
  std::vector<Rec> recs;
  size_t bytes32 = 0, bytes16 = 0;
  for (auto& [name, r] : tensors->obj) {
    Rec rec; rec.name = prefix + "/" + name; rec.e = {};
    rec.file = r.get("file")->str;
    const std::string& dtype = r.get("dtype")->str;
    size_t n = 1; std::vector<int64_t> shape;
    for (auto& d : r.get("shape")->arr) { n *= (size_t)d.num; shape.push_back((int64_t)d.num); }
    rec.e.n = n;
    rec.e.src = r.get("byteOffset") ? (u64)r.get("byteOffset")->num : 0;
    if (dtype == "float32") rec.e.kind = 0;
    else if (dtype == "float16") rec.e.kind = 1;
    else if (dtype == "int8") {   // symmetric: a code a byte and a float16 scale a block
      rec.e.kind = 2; rec.e.bits = 8; rec.e.block = (uint)r.get("block")->num; rec.e.scale = (u64)r.get("scaleOffset")->num;
    }
    else if (dtype.size() == 4 && !dtype.compare(0, 3, "int") && dtype[3] >= '1' && dtype[3] <= '7') {
      rec.e.kind = 3; rec.e.bits = dtype[3] - '0';
      rec.e.block = (uint)r.get("block")->num;
      rec.e.scale = (u64)r.get("scaleOffset")->num;
      const Json* z = r.get("zeroOffset");
      if (!z) die("%s: %s with no zero offset (a symmetric code this port does not read)", rec.name.c_str(), dtype.c_str());
      rec.e.zero = (u64)z->num;
    } else die("%s: unsupported dtype %s", rec.name.c_str(), dtype.c_str());
    rec.out16 = asHalf && asHalf(rec.name, n);
    rec.e.out16 = rec.out16;
    const bool sw = rec.out16 && swiglu && swiglu(rec.name) && shape.size() == 2 && shape[1] % 16 == 0;
    if (sw) rec.e.pad = (uint)(shape[1] / 2);
    rec.resident = resident && rec.e.kind >= 2 && resident(rec.name, n);   // (codes only: a float tensor is decoded)
    if (rec.resident) {
      Tensor x; x.shape = shape; x.n = n; x.segment = -1; x.swiglu = sw;
      if (t.count(rec.name)) die("%s is in two bundles", rec.name.c_str());
      t[rec.name] = x;
      recs.push_back(rec);
      continue;
    }
    size_t& at = rec.out16 ? bytes16 : bytes32;
    at = (at + 15) / 16 * 16;
    rec.e.dst = at;
    at += n * (rec.out16 ? 2 : 4);
    Tensor x; x.shape = shape; x.n = n; x.segment = -1; x.swiglu = sw;
    if (t.count(rec.name)) die("%s is in two bundles", rec.name.c_str());
    t[rec.name] = x;
    recs.push_back(rec);
  }
  char* base32 = bytes32 ? (char*)alloc(bytes32) : nullptr;
  char* base16 = bytes16 ? (char*)alloc(bytes16) : nullptr;
  weightHeld += bytes32 + bytes16;
  for (char* b : {base32, base16}) if (b) bundleAllocs[prefix].push_back(b);
  for (auto& rec : recs) {
    if (rec.resident) continue;
    Tensor& x = t[rec.name];
    if (rec.out16) { x.f16 = (half*)(base16 + rec.e.dst); rec.e.dst = (u64)x.f16; }
    else { x.f32 = (float*)(base32 + rec.e.dst); rec.e.dst = (u64)x.f32; }
  }
  // each shard mapped (no copy: the GPU reads it where the file is) and its tensors decoded in one dispatch
  std::map<std::string, std::vector<DecodeEntry>> byFile;
  std::map<std::string, std::vector<const Rec*>> residentByFile;
  for (auto& rec : recs) if (rec.resident) residentByFile[rec.file].push_back(&rec); else byFile[rec.file].push_back(rec.e);
  for (auto& [file, list] : residentByFile) byFile[file];      // (a shard of resident tensors alone is mapped too)
  std::vector<void*> maps;
  for (auto& [file, entries] : byFile) {
    size_t n;
    // (a bundle as published keeps its shards under `shards/`, a local export beside manifest.json - cf-fetch rfd4p
    // writes the first; either is read)
    std::string path = dir + "/" + file;
    struct stat st;
    if (stat(path.c_str(), &st) != 0 && stat((dir + "/shards/" + file).c_str(), &st) == 0) path = dir + "/shards/" + file;
    void* raw = mapFile(path, &n);
    auto rl = residentByFile.find(file);
    if (rl != residentByFile.end()) {          // its resident tensors read where they lie: the shard stays mapped
      bundleMaps[prefix].push_back(raw);
      for (const Rec* r : rl->second) {
        const DecodeEntry& e = r->e;
        size_t codeBytes = e.kind == 2 ? e.n : (e.n * e.bits + 7) / 8, groups = (e.n + e.block - 1) / e.block;
        size_t end = std::max<size_t>(e.src + codeBytes, std::max<size_t>(e.scale, e.zero) + 2 * groups);
        if (end > n) die("%s/%s is shorter than its manifest says", dir.c_str(), file.c_str());
        size_t bytes = codeBytes + groups * (e.kind == 2 ? 2 : 4);
        codes[r->name] = Codes{(const uchar*)raw, e, bytes};
        residentHeld += bytes;
      }
    } else maps.push_back(raw);
    for (auto& e : entries) {
      size_t end = e.kind == 0 ? e.src + 4 * e.n : e.kind == 1 ? e.src + 2 * e.n : e.src + (e.n * e.bits + 7) / 8;
      if (end > n) die("%s/%s is shorter than its manifest says", dir.c_str(), file.c_str());
    }
    for (size_t t0 = 0; t0 < entries.size(); t0 += 65535) {
      size_t cnt = std::min<size_t>(65535, entries.size() - t0);
      DecodeEntry* table = uploadNew(entries.data() + t0, cnt);
      DecodeArgs a{(const uchar*)raw, table};
      dispatch("lf_decode", &a, sizeof a, Grid{64, (uint32_t)cnt, 1}, 256, 0, "bundle decode");
      release(table);
    }
  }
  for (void* p : maps) unmapFile(p);
}

// ---------------------------------------------------------------- the weight walk
namespace {
struct Src { std::string file; DecodeEntry e; std::vector<long long> shape; bool hasDelta = false; std::string dfile; DecodeEntry de; };
Json readJson(const std::string& path) {
  std::ifstream in(path);
  if (!in) die("no %s", path.c_str());
  return Json::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
}
Src record(const std::string& where, const std::string& name, const Json& r) {
  Src x; x.e = {};
  x.file = where + "/" + r.get("file")->str;
  const std::string& dtype = r.get("dtype")->str;
  size_t n = 1;
  for (auto& d : r.get("shape")->arr) { n *= (size_t)d.num; x.shape.push_back((long long)d.num); }
  x.e.n = n;
  x.e.src = r.get("byteOffset") ? (u64)r.get("byteOffset")->num : 0;
  if (dtype == "float32") x.e.kind = 0;
  else if (dtype == "float16") x.e.kind = 1;
  else if (dtype == "int8") {   // symmetric: a code a byte and a float16 scale a block
    x.e.kind = 2; x.e.bits = 8; x.e.block = (uint)r.get("block")->num; x.e.scale = (u64)r.get("scaleOffset")->num;
  }
  else if (dtype.size() == 4 && !dtype.compare(0, 3, "int") && dtype[3] >= '1' && dtype[3] <= '7') {
    x.e.kind = 3; x.e.bits = dtype[3] - '0'; x.e.block = (uint)r.get("block")->num;
    x.e.scale = (u64)r.get("scaleOffset")->num;
    const Json* z = r.get("zeroOffset");
    if (!z) die("%s: %s with no zero offset", name.c_str(), dtype.c_str());
    x.e.zero = (u64)z->num;
  } else die("%s: unsupported dtype %s", name.c_str(), dtype.c_str());
  return x;
}
// ---------------------------------------------------------------- af3-any-model blobs
// A blob (<model>.bin.zst) is a stream of records - [scope, name, dtype, shape, bytes] - decompressed once into
// `<blob>.raw/NNN` shards of at most 256 MB, cut at record boundaries (never before an int8 tensor's `__q_scale`), with
// `done` listing them: the cache cuda/af3 keeps too. zstd is linked into the port binaries
// (build.sh): its functions are found in the process itself.
struct ZIn { const void* src; size_t size, pos; };
struct ZOut { void* dst; size_t size, pos; };
std::vector<std::string> blobShards(const std::string& blob) {
  std::string dir = blob + ".raw";
  auto listed = [&]() {
    std::vector<std::string> out; std::ifstream done(dir + "/done"); std::string f;
    while (done >> f) out.push_back(dir + "/" + f);
    return out;
  };
  if (auto have = listed(); !have.empty()) return have;
  void* self = dlopen(nullptr, RTLD_NOW);
  auto sym = [&](const char* n) { void* f = dlsym(self, n); if (!f) die("reading %s needs zstd, and this binary has no %s", blob.c_str(), n); return f; };
  auto create = (void* (*)())sym("ZSTD_createDStream");
  auto init = (size_t (*)(void*))sym("ZSTD_initDStream");
  auto step = (size_t (*)(void*, ZOut*, ZIn*))sym("ZSTD_decompressStream");
  auto isError = (unsigned (*)(size_t))sym("ZSTD_isError");
  auto errName = (const char* (*)(size_t))sym("ZSTD_getErrorName");
  auto freeStream = (size_t (*)(void*))sym("ZSTD_freeDStream");
  FILE* in = fopen(blob.c_str(), "rb");
  if (!in) die("cannot read %s", blob.c_str());
  std::string tmp = dir + ".part." + std::to_string(getpid());
  mkdir(tmp.c_str(), 0755);
  const size_t SHARD = (size_t)256 << 20;
  std::vector<char> pending; std::vector<std::string> names; FILE* out = nullptr; size_t inShard = 0;
  auto emit = [&](bool all) {
    size_t at = 0;
    for (;;) {
      if (pending.size() - at < 20) break;
      int32_t h[5]; memcpy(h, pending.data() + at, 20);
      size_t len = 20 + (size_t)h[0] + h[1] + h[2] + 4 * (size_t)h[3] + (size_t)(uint32_t)h[4];
      if (pending.size() - at < len) break;
      std::string nm(pending.data() + at + 20 + h[0], (size_t)h[1]);
      bool scale = nm.size() > 9 && !nm.compare(nm.size() - 9, 9, "__q_scale");
      if (!out || (inShard > 0 && inShard + len > SHARD && !scale)) {
        if (out) fclose(out);
        char file[16]; snprintf(file, sizeof file, "%03zu", names.size()); names.push_back(file);
        out = fopen((tmp + "/" + file).c_str(), "wb"); inShard = 0;
        if (!out) die("cannot write %s/%s", tmp.c_str(), file);
      }
      fwrite(pending.data() + at, 1, len, out); inShard += len; at += len;
    }
    pending.erase(pending.begin(), pending.begin() + at);
    if (all && !pending.empty()) die("%s: a truncated record", blob.c_str());
  };
  void* ds = create(); init(ds);
  std::vector<char> ib(1 << 20), ob(1 << 22);
  size_t got, last = 0;
  auto take = [&](ZIn& zi) {
    ZOut zo{ob.data(), ob.size(), 0};
    last = step(ds, &zo, &zi);
    if (isError(last)) die("%s: %s", blob.c_str(), errName(last));
    pending.insert(pending.end(), ob.data(), ob.data() + zo.pos);
    if (pending.size() > ((size_t)64 << 20)) emit(false);
    return zo.pos;
  };
  while ((got = fread(ib.data(), 1, ib.size(), in)) > 0) { ZIn zi{ib.data(), got, 0}; while (zi.pos < zi.size) take(zi); }
  while (last != 0) { ZIn zi{nullptr, 0, 0}; if (take(zi) == 0) break; }
  freeStream(ds); fclose(in);
  if (last != 0) die("%s: a truncated stream", blob.c_str());
  emit(true);
  if (out) fclose(out);
  { std::ofstream done(tmp + "/done"); for (auto& n : names) done << n << "\n"; }
  if (rename(tmp.c_str(), dir.c_str())) die("cannot write %s", dir.c_str());
  return listed();
}
// the one *.bin.zst a directory holds, or "" when the directory is a bundle (a manifest.json)
std::string findBlob(const std::string& dir) {
  struct stat st;
  if (!stat((dir + "/manifest.json").c_str(), &st)) return "";
  std::vector<std::string> found;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n.size() > 8 && n.compare(n.size() - 8, 8, ".bin.zst") == 0) found.push_back(n); }
    closedir(d);
  }
  if (found.size() != 1) die("%s holds %s and no manifest.json", dir.c_str(), found.empty() ? "no *.bin.zst" : "more than one *.bin.zst");
  return dir + "/" + found[0];
}
// a blob's companion <model>.lm.npz (af3-any-model's ESMFold2: the language-model shim beside the folding network) - stored
// float32 arrays, C or Fortran order - written once as one shard of records, scope "lm", in `<npz>.raw/000`
// (cuda/af3/src/common.cuh's npzShards, the same bytes)
std::vector<std::string> npzShards(const std::string& npz) {
  std::string dir = npz + ".raw", shard = dir + "/000";
  { std::ifstream done(dir + "/done"); if (done) return {shard}; }
  std::ifstream in(npz, std::ios::binary);
  std::string z((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  auto u16 = [&](size_t at) { return (uint32_t)(uint8_t)z[at] | (uint32_t)(uint8_t)z[at + 1] << 8; };
  auto u32 = [&](size_t at) { return u16(at) | u16(at + 2) << 16; };
  auto u64 = [&](size_t at) { return (uint64_t)u32(at) | (uint64_t)u32(at + 4) << 32; };
  auto fail = [&](const std::string& why) { die("%s: %s", npz.c_str(), why.c_str()); };
  size_t eocd = z.rfind(std::string("PK\x05\x06", 4));
  if (z.size() < 22 || eocd == std::string::npos) fail("not a zip");
  uint64_t entries = u16(eocd + 10), cd = u32(eocd + 16);
  if (cd == 0xffffffffu || entries == 0xffff) {      // (zip64: the record the locator names)
    size_t loc = z.rfind(std::string("PK\x06\x07", 4));
    if (loc == std::string::npos) fail("a zip64 archive with no locator");
    size_t e64 = (size_t)u64(loc + 8);
    entries = u64(e64 + 32); cd = u64(e64 + 48);
  }
  std::string tmp = dir + ".part." + std::to_string(getpid());
  mkdir(tmp.c_str(), 0755);
  FILE* out = fopen((tmp + "/000").c_str(), "wb");
  if (!out) fail("cannot write " + tmp);
  size_t at = (size_t)cd;
  for (uint64_t k = 0; k < entries; ++k) {
    if (u32(at) != 0x02014b50u) fail("a malformed central directory");
    uint32_t method = u16(at + 10), nameLen = u16(at + 28), extraLen = u16(at + 30), commentLen = u16(at + 32);
    uint64_t csize = u32(at + 20), local = u32(at + 42);
    std::string name = z.substr(at + 46, nameLen);
    for (size_t e = at + 46 + nameLen; e + 4 <= at + 46 + nameLen + extraLen;) {     // (zip64 sizes and offset)
      uint32_t id = u16(e), len = u16(e + 2); size_t f = e + 4;
      if (id == 1) {
        if (u32(at + 24) == 0xffffffffu) f += 8;
        if (csize == 0xffffffffu) { csize = u64(f); f += 8; }
        if (local == 0xffffffffu) local = u64(f);
      }
      e += 4 + len;
    }
    at += 46 + nameLen + extraLen + commentLen;
    if (method != 0) fail(name + " is compressed");
    size_t data = (size_t)local + 30 + u16((size_t)local + 26) + u16((size_t)local + 28);
    if (z.compare(data, 6, "\x93NUMPY") != 0) fail(name + " is not a .npy");
    size_t hlen = z[data + 6] == 1 ? u16(data + 8) : u32(data + 8), hstart = data + (z[data + 6] == 1 ? 10 : 12);
    std::string h = z.substr(hstart, hlen);
    const bool fortran = h.find("'fortran_order': True") != std::string::npos;
    if (h.find("'descr': '<f4'") == std::string::npos || (!fortran && h.find("'fortran_order': False") == std::string::npos))
      fail(name + " is not little-endian float32: " + h);
    std::vector<int32_t> shape;
    { size_t a0 = h.find("'shape': ("), a1 = h.find(')', a0);
      std::stringstream ss(h.substr(a0 + 10, a1 - a0 - 10)); std::string d;
      while (std::getline(ss, d, ',')) { d.erase(0, d.find_first_not_of(' ')); if (!d.empty()) shape.push_back(std::stoi(d)); } }
    size_t n = 1; for (int32_t d : shape) n *= (size_t)d;
    if (hstart + hlen + 4 * n > z.size() || 4 * n + (hstart + hlen - data) != csize) fail(name + ": its size disagrees with its header");
    std::string key = name.size() > 4 && !name.compare(name.size() - 4, 4, ".npy") ? name.substr(0, name.size() - 4) : name;
    const std::string scope = "lm", dtype = "float32";
    int32_t rh[5] = {(int32_t)scope.size(), (int32_t)key.size(), (int32_t)dtype.size(), (int32_t)shape.size(), (int32_t)(4 * n)};
    fwrite(rh, 4, 5, out); fwrite(scope.data(), 1, scope.size(), out); fwrite(key.data(), 1, key.size(), out);
    fwrite(dtype.data(), 1, dtype.size(), out); fwrite(shape.data(), 4, shape.size(), out);
    if (!fortran) { fwrite(z.data() + hstart + hlen, 1, 4 * n, out); continue; }
    // (a Fortran-order array - numpy writes a transposed view so - written in C order, as a blob's record is)
    std::vector<float> f(n), c(n);
    memcpy(f.data(), z.data() + hstart + hlen, 4 * n);
    std::vector<size_t> idx(shape.size(), 0);
    for (size_t e = 0; e < n; ++e) {
      size_t src = 0, stride = 1;
      for (size_t d = 0; d < shape.size(); ++d) { src += idx[d] * stride; stride *= (size_t)shape[d]; }
      c[e] = f[src];
      for (size_t d = shape.size(); d-- > 0;) { if (++idx[d] < (size_t)shape[d]) break; idx[d] = 0; }
    }
    fwrite(c.data(), 4, n, out);
  }
  if (fclose(out)) fail("cannot write " + tmp);
  { std::ofstream done(tmp + "/done"); done << "000\n"; }
  if (rename(tmp.c_str(), dir.c_str())) fail("cannot write " + dir);
  return {shard};
}
// every tensor of a decompressed blob - and of a companion *.lm.npz beside it - as a source: float32, float16, bfloat16, or
// int8 with its float32 scales. `convention`: af3-any-model's `__meta__/__convention__` record, 0 where there is none -
// read by its dtype (one int32; anything else is refused rather than reinterpreted: colabfold-cuda 156cde6)
std::map<std::string, Src> blobSources(const std::string& blob, int32_t* convention = nullptr) {
  struct Rec { std::string dtype; std::vector<long long> shape; size_t offset, bytes; std::string file; };
  std::map<std::string, Rec> recs;
  std::vector<std::string> shards = blobShards(blob);
  {
    std::string dir = blob.substr(0, blob.rfind('/'));
    if (DIR* d = opendir(dir.c_str())) {
      std::string npzFile;
      while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n.size() > 7 && !n.compare(n.size() - 7, 7, ".lm.npz")) npzFile = dir + "/" + n; }
      closedir(d);
      if (!npzFile.empty()) for (auto& s : npzShards(npzFile)) shards.push_back(s);
    }
  }
  for (const std::string& shard : shards) {
    FILE* f = fopen(shard.c_str(), "rb");
    if (!f) die("cannot read %s", shard.c_str());
    size_t at = 0;
    for (;;) {
      int32_t h[5];
      if (fread(h, 4, 5, f) != 5) break;
      std::string scope(h[0], 0), name(h[1], 0), dtype(h[2], 0);
      std::vector<int32_t> shape(h[3]);
      if (fread(scope.data(), 1, h[0], f) != (size_t)h[0] || fread(name.data(), 1, h[1], f) != (size_t)h[1] ||
          fread(dtype.data(), 1, h[2], f) != (size_t)h[2] || fread(shape.data(), 4, h[3], f) != (size_t)h[3])
        die("%s: a truncated record", shard.c_str());
      at += 20 + h[0] + h[1] + h[2] + 4 * (size_t)h[3];
      recs[scope + "/" + name] = {dtype, std::vector<long long>(shape.begin(), shape.end()), at, (size_t)(uint32_t)h[4], shard};
      if (scope == "__meta__" && name == "__convention__") {
        size_t count = 1; for (int32_t d : shape) count *= (size_t)d;
        if (dtype != "int32" || count != 1 || (uint32_t)h[4] != 4)
          die("%s: __meta__/__convention__ is %s with %zu element(s) in %u bytes, not one int32", shard.c_str(), dtype.c_str(),
              count, (unsigned)(uint32_t)h[4]);
        int32_t v = 0;
        if (fread(&v, 4, 1, f) != 1) die("%s: a truncated record", shard.c_str());
        if (convention) *convention = v;
      }
      at += (size_t)(uint32_t)h[4];
      fseek(f, (long)at, SEEK_SET);
    }
    fclose(f);
  }
  std::map<std::string, Src> out;
  for (auto& [name, r] : recs) {
    if (!name.compare(0, 9, "__meta__/")) continue;
    if (name.size() > 9 && !name.compare(name.size() - 9, 9, "__q_scale")) continue;
    Src x; x.e = {}; x.file = r.file; x.shape = r.shape;
    size_t n = 1; for (long long d : r.shape) n *= (size_t)d;
    x.e.n = n; x.e.src = r.offset;
    if (r.dtype == "float32") x.e.kind = 0;
    else if (r.dtype == "float16") x.e.kind = 1;
    else if (r.dtype == "uint16") x.e.kind = 7;
    else if (r.dtype == "int8") {
      auto sc = recs.find(name + "__q_scale");
      if (sc == recs.end() || sc->second.dtype != "float32" || r.shape.empty() || sc->second.file != r.file)
        die("%s: int8 with no float32 __q_scale beside it", name.c_str());
      const auto& ss = sc->second.shape;
      if (ss.back() != r.shape.back() || (ss.size() != 1 && ss.size() != 2)) die("%s: a __q_scale of an unknown layout", name.c_str());
      x.e.kind = 6; x.e.scale = sc->second.offset; x.e.block = (uint)r.shape.back();
      x.e.zero = n / x.e.block; x.e.bits = ss.size() == 1 ? 1 : (uint)ss[0];
    } else die("%s: unsupported blob dtype %s", name.c_str(), r.dtype.c_str());
    out[name] = x;
  }
  return out;
}

std::map<std::string, Src> sources(const std::string& dir, const std::string& deltaDir, std::map<std::string, double>* meta,
                                   int32_t* convention = nullptr) {
  std::string blob = findBlob(dir);
  if (!blob.empty()) {
    if (!deltaDir.empty()) die("a delta over an af3-any-model blob");
    return blobSources(blob, convention);
  }
  Json m = readJson(dir + "/manifest.json");
  if (meta)
    for (const char* block : {"trunk", "languageModel"})
      if (const Json* b = m.get(block))
        for (auto& [k, v] : b->obj) if (v.t == Json::NUM) (*meta)["meta/" + k] = v.num;
  std::map<std::string, Src> out;
  for (auto& [name, r] : m.get("tensors")->obj) out[name] = record(dir, name, r);
  if (deltaDir.empty()) return out;
  Json dm = readJson(deltaDir + "/manifest.json");
  const Json* header = dm.get("delta"); const Json* dt = dm.get("tensors");
  if (!header || !dt) die("%s carries no delta header - it is not a delta", deltaDir.c_str());
  auto names = [&](const char* key) { std::vector<std::string> v; if (const Json* l = header->get(key)) for (auto& x : l->arr) v.push_back(x.str); return v; };
  for (auto& n : names("absent")) out.erase(n);
  for (auto& n : names("whole")) {
    const Json* r = dt->get(n);
    if (!r) die("%s: the delta names %s whole and holds no such tensor", deltaDir.c_str(), n.c_str());
    out[n] = record(deltaDir, n, *r);
  }
  for (auto& n : names("addTo")) {
    const Json* r = dt->get(n);
    auto it = out.find(n);
    if (!r || it == out.end()) die("%s: %s is addTo but missing from the delta or the base", deltaDir.c_str(), n.c_str());
    Src d = record(deltaDir, n, *r);
    if (d.e.n != it->second.e.n) die("%s: %s differs in length from its base", deltaDir.c_str(), n.c_str());
    it->second.hasDelta = true; it->second.dfile = d.file; it->second.de = d.e;
  }
  return out;
}
// decode entries file by file: each shard mapped, its plain entries first and the accumulating ones after
void decodeAll(std::vector<std::pair<std::string, DecodeEntry>>& entries) {
  std::map<std::string, std::vector<DecodeEntry>> byFile[2];
  for (auto& [f, e] : entries) byFile[(e.flags & 2) ? 1 : 0][f].push_back(e);
  for (int pass = 0; pass < 2; ++pass)
    for (auto& [file, list] : byFile[pass]) {
      size_t n;
      void* raw = mapFile(file, &n);
      for (size_t t0 = 0; t0 < list.size(); t0 += 65535) {
        size_t cnt = std::min<size_t>(65535, list.size() - t0);
        DecodeEntry* table = uploadNew(list.data() + t0, cnt);
        DecodeArgs a{(const uchar*)raw, table};
        dispatch("lf_decode", &a, sizeof a, Grid{64, (uint32_t)cnt, 1}, 256, 0, "bundle decode");
        release(table);
      }
      unmapFile(raw);
    }
}
}  // namespace

const Model::Int8Matrix& Model::int8(const std::string& name) const {
  auto it = int8s.find(name);
  if (it == int8s.end()) die("no resident int8 matrix %s", name.c_str());
  return it->second;
}
void Model::loadBlobResident(const std::string& dir, const std::string& prefix, const std::string& residentPrefix) {
  std::string blob = findBlob(dir);
  if (blob.empty()) die("%s is not an af3-any-model blob directory", dir.c_str());
  std::map<std::string, Src> src = blobSources(blob);
  std::map<std::string, const uchar*> mapped;
  std::vector<std::string> lines;
  for (auto& [name, x] : src) {
    if (x.e.kind == 6 && !name.compare(0, residentPrefix.size(), residentPrefix)) {
      auto m = mapped.find(x.file);
      if (m == mapped.end()) {
        size_t n; void* p = mapFile(x.file, &n);
        residentMaps.push_back(p);
        m = mapped.emplace(x.file, (const uchar*)p).first;
      }
      int8s[prefix + "/" + name] = {m->second + x.e.src, m->second + x.e.scale, (size_t)x.e.zero, (int)x.e.block, (int)x.e.bits};
      continue;
    }
    lines.push_back("b " + prefix + "/" + name + " " + name + " 0 " + std::to_string(x.e.n));
    lines.push_back("m " + prefix + "/" + name + "#r " + std::to_string(x.shape.size()));
    for (size_t k = 0; k < x.shape.size(); ++k) lines.push_back("m " + prefix + "/" + name + "#" + std::to_string(k) + " " + std::to_string(x.shape[k]));
  }
  loadBundleWalk(dir, lines);
}
std::map<std::string, std::vector<long long>> Model::bundleShapes(const std::string& dir, const std::string& deltaDir, bool forWalk) {
  std::map<std::string, std::vector<long long>> out;
  int32_t convention = 0;
  for (auto& [n, s] : sources(dir, deltaDir, nullptr, &convention)) out[n] = s.shape;
  // 🔴 THE CONVENTION RECORD NAMED TO A WEIGHT WALK (colabfold-cuda a661091): af3_weights.h reads its presence as a blob
  // converted at af3-any-model's convention 3 or later, whose chai-1 confidence single->pair halves are stored straight,
  // and its absence as an older blob's crossed halves. blobSources leaves every __meta__ record out, so the walk saw
  // none and "uncrossed" any blob stamped 3 or later - its two projections swapped (on CUDA, PAE up to 0.3 A against
  // the same weights stored with no record)
  if (forWalk && convention >= 3) out["__meta__/__convention__"] = {1};
  return out;
}

void Model::loadBundleWalk(const std::string& dir, const std::vector<std::string>& lines, const std::string& deltaDir,
                           const std::function<bool(const std::string&, size_t)>& asHalf,
                           const std::function<bool(const std::string&)>& own) {
  std::map<std::string, Src> src = sources(dir, deltaDir, &metaV);
  struct Part { char op; int rank; i64 dims[6], ds[6], s[2][6]; i64 dst, off[2]; std::string from[2]; };
  struct Target { std::string name; size_t n = 0; char kind = 0; std::string from; size_t first = 0; std::vector<float> consts;
                  std::vector<Part> parts; bool isInt = false, half = false, owned = false; void* own = nullptr; size_t at = 0; };
  std::vector<Target> targets;
  std::map<std::string, size_t> targetOf;
  auto target = [&](const std::string& name, size_t n) -> Target& {
    auto it = targetOf.find(name);
    if (it != targetOf.end()) {
      if (targets[it->second].n != n) die("the weight walk gives %s two lengths", name.c_str());
      return targets[it->second];
    }
    targetOf[name] = targets.size();
    targets.push_back({}); targets.back().name = name; targets.back().n = n;
    return targets.back();
  };
  for (const std::string& line : lines) {
    std::istringstream in(line); char kind; std::string name; in >> kind >> name;
    if (kind == 'm') { double v; in >> v; metaV[name] = v; continue; }
    if (kind == 'D') continue;
    if (kind == 'b') {
      std::string from; size_t first, n; in >> from >> first >> n;
      auto it = src.find(from);
      if (it == src.end() || first + n > it->second.e.n) die("the weight walk: %s does not hold [%zu, %zu) of %s", dir.c_str(), first, first + n, from.c_str());
      Target& t = target(name, n); t.kind = 'b'; t.from = from; t.first = first;
    } else if (kind == 'z') { size_t n; in >> n; target(name, n).kind = 'z'; }
    else if (kind == 'c') {
      size_t n; in >> n; Target& t = target(name, n); t.kind = 'c'; t.consts.resize(n);
      for (size_t k = 0; k < n; ++k) in >> t.consts[k];
    } else if (kind == 'p') {
      size_t n; Part p{}; in >> n >> p.op >> p.rank;
      if (p.rank < 1 || p.rank > 6) die("the weight walk: a malformed p line for %s", name.c_str());
      for (int k = 0; k < p.rank; ++k) in >> p.dims[k];
      in >> p.dst;
      for (int k = 0; k < p.rank; ++k) in >> p.ds[k];
      int nsrc = p.op == 'o' ? 0 : p.op == 'x' ? 2 : 1;
      for (int q = 0; q < nsrc; ++q) {
        in >> p.from[q] >> p.off[q];
        for (int k = 0; k < p.rank; ++k) in >> p.s[q][k];
        if (!src.count(p.from[q])) die("the weight walk: %s has no %s (another export of the bundle?)", dir.c_str(), p.from[q].c_str());
      }
      if (in.fail()) die("the weight walk: a malformed p line for %s", name.c_str());
      Target& t = target(name, n); t.kind = 'p'; t.parts.push_back(p);
      if (p.op == 'i') t.isInt = true;
    } else die("the weight walk: a line of kind %c", kind);
  }
  // the destinations: float32 tensors in one allocation, float16 ones in another - a slice decoded straight into its
  // half (no float32 copy of it is ever made), the half tensors built from parts or literals first and contiguous, so
  // they alone are assembled in float32 scratch and converted in one pass
  size_t n32 = 0, n16 = 0, nStaged = 0;
  for (auto& t : targets) {
    t.half = asHalf && !t.isInt && asHalf(t.name, t.n);
    t.owned = own && t.kind == 'b' && !t.isInt && own(t.name);       // (a slice decoded straight into its own allocation)
    if (t.owned) t.own = alloc(t.n * (t.half ? 2 : 4));
  }
  for (int pass = 0; pass < 3; ++pass)
    for (auto& t : targets) {
      if (t.owned) continue;
      bool staged = t.half && (t.kind == 'p' || t.kind == 'c');
      if (pass != (t.half ? (staged ? 0 : 1) : 2)) continue;
      size_t& at = t.half ? n16 : n32;
      at = (at + 7) / 8 * 8; t.at = at; at += t.n;
      if (staged) nStaged = n16;
    }
  float* base32 = n32 ? (float*)alloc(n32 * 4) : nullptr;
  half* base16 = n16 ? (half*)alloc(n16 * 2) : nullptr;
  float* temp16 = nStaged ? (float*)alloc(nStaged * 4) : nullptr;
  if (base32) blocks.push_back({(char*)base32, n32 * 4});
  if (base16) blocks.push_back({(char*)base16, n16 * 2});
  weightHeld += n32 * 4 + n16 * 2;
  for (auto& t : targets) if (t.owned) weightHeld += t.n * (t.half ? 2 : 4);
  auto dstOf = [&](const Target& t) { return t.half ? temp16 + t.at : base32 + t.at; };    // (a staged half's float32 home)
  // the sources the parts gather from, whole, into scratch
  std::map<std::string, float*> scratchOf;
  size_t nScratch = 0;
  std::map<std::string, size_t> scratchAt;
  for (auto& t : targets) for (auto& p : t.parts) for (int q = 0; q < 2; ++q)
    if (!p.from[q].empty() && !scratchAt.count(p.from[q])) { nScratch = (nScratch + 7) / 8 * 8; scratchAt[p.from[q]] = nScratch; nScratch += src[p.from[q]].e.n; }
  float* scratchBase = nScratch ? (float*)alloc(nScratch * 4) : nullptr;
  std::vector<std::pair<std::string, DecodeEntry>> entries;
  auto decodeInto = [&](const Src& s, float* dst, size_t first, size_t n) {
    DecodeEntry e = s.e; e.dst = (u64)dst; e.first = first; e.n = n; e.out16 = 0; e.flags = s.hasDelta ? 1 : 0;
    entries.push_back({s.file, e});
    if (s.hasDelta) { DecodeEntry d = s.de; d.dst = (u64)dst; d.first = first; d.n = n; d.out16 = 0; d.flags = 2; entries.push_back({s.dfile, d}); }
  };
  for (auto& [name, at] : scratchAt) decodeInto(src[name], scratchBase + at, 0, src[name].e.n);
  for (auto& t : targets) {
    if (t.kind != 'b') continue;
    if (!t.half) { decodeInto(src[t.from], t.owned ? (float*)t.own : base32 + t.at, t.first, t.n); continue; }
    // straight into float16: the slice rounded once (a delta's base rounded, then the delta added and rounded)
    const Src& sr = src[t.from];
    DecodeEntry e = sr.e; e.dst = (u64)(t.owned ? (half*)t.own : base16 + t.at); e.first = t.first; e.n = t.n; e.out16 = 1; e.flags = 0;
    entries.push_back({sr.file, e});
    if (sr.hasDelta) { DecodeEntry d = sr.de; d.dst = e.dst; d.first = t.first; d.n = t.n; d.out16 = 1; d.flags = 2; entries.push_back({sr.dfile, d}); }
  }
  decodeAll(entries);
  // zeros (the allocations are zeroed), literal values, and the parts
  for (auto& t : targets) if (t.kind == 'c') upload(dstOf(t), t.consts.data(), t.n * 4);
  std::vector<GatherPart> parts;
  for (auto& t : targets)
    for (auto& p : t.parts) {
      GatherPart g{}; g.dst = (u64)(dstOf(t) + p.dst); g.rank = p.rank; g.op = p.op; g.n = 1;
      for (int k = 0; k < p.rank; ++k) { g.dims[k] = p.dims[k]; g.n *= p.dims[k]; g.ds[k] = p.ds[k]; g.s0[k] = p.s[0][k]; g.s1[k] = p.s[1][k]; }
      if (!p.from[0].empty()) g.src0 = (u64)(scratchBase + scratchAt[p.from[0]] + p.off[0]);
      if (!p.from[1].empty()) g.src1 = (u64)(scratchBase + scratchAt[p.from[1]] + p.off[1]);
      parts.push_back(g);
    }
  for (size_t t0 = 0; t0 < parts.size(); t0 += 65535) {
    size_t cnt = std::min<size_t>(65535, parts.size() - t0);
    GatherPart* table = uploadNew(parts.data() + t0, cnt);
    GatherArgs a{table};
    dispatch("lf_gather", &a, sizeof a, Grid{64, (uint32_t)cnt, 1}, 256, 0, "weight gather");
    release(table);
  }
  if (nStaged) toHalf(temp16, base16, nStaged);
  // the tensors, with their shapes from the walk's own metadata
  for (auto& t : targets) {
    Tensor x; x.n = t.n; x.segment = -1; x.owned = t.owned;
    if (t.half) x.f16 = t.owned ? (half*)t.own : base16 + t.at;
    else { x.f32 = t.owned ? (float*)t.own : base32 + t.at; if (t.isInt) x.i32 = (int*)x.f32; }
    auto r = metaV.find(t.name + "#r");
    if (r != metaV.end()) for (int k = 0; k < (int)r->second; ++k) x.shape.push_back((int64_t)metaV[t.name + "#" + std::to_string(k)]);
    else x.shape = {(int64_t)t.n};
    if (t.isInt) x.f32 = nullptr;
    if (this->t.count(t.name)) die("%s is in two bundles", t.name.c_str());
    this->t[t.name] = x;
  }
  sync();
  if (scratchBase) release(scratchBase);
  if (temp16) release(temp16);
}

void Model::loadInput(const std::string& dir) {
  ++inputGen;
  std::ifstream idx(dir + "/model.idx");
  if (!idx) die("no %s/model.idx", dir.c_str());
  int fd = open((dir + "/model.bin").c_str(), O_RDONLY);
  if (fd < 0) die("no %s/model.bin", dir.c_str());
  struct stat st; fstat(fd, &st);
  size_t bytes = (size_t)st.st_size;
  char* buf = (char*)alloc(std::max<size_t>(bytes, 16));
  inputBuffers.push_back(buf);
  sync();                                   // (the buffer is written on the host)
  char* h = (char*)host(buf);
  // 🔴 AT MOST 1 GiB A CALL, BECAUSE macOS REFUSES A LARGER ONE. `read`/`pread` with a count above INT_MAX
  // fails outright with EINVAL on Darwin and the BSDs - it does not return a short read - so asking for the
  // whole file in one call fails on the FIRST attempt for any input over 2 GiB and the loop dies having read
  // nothing. That is why the 400-token stage oracle could not be opened at all: 3,972,644,800 bytes, and the
  // error ("cannot read .../model.bin") looks exactly like a corrupt or truncated file rather than a limit in
  // the reader. The offsets themselves are in WORDS (993,161,200 at that size) and fit in an int, so nothing
  // else here overflows; it is only the byte count handed to one call.
  for (size_t got = 0; got < bytes;) {
    const size_t want = std::min<size_t>(bytes - got, (size_t)1 << 30);
    ssize_t r = pread(fd, h + got, want, (off_t)got);
    // r == 0 is EOF - a file shorter than `stat` reported - and carries no errno, so printing one there
    // would be a stale number in the one message this change exists to stop being misleading
    if (r == 0) die("cannot read %s/model.bin: ended at %zu of %zu bytes", dir.c_str(), got, bytes);
    if (r < 0) die("cannot read %s/model.bin (%zu of %zu bytes, errno %d: %s)", dir.c_str(), got, bytes,
                   errno, strerror(errno));
    got += (size_t)r;
  }
  close(fd);
  std::string line;
  while (std::getline(idx, line)) {
    std::istringstream ls(line); char kind; std::string name; ls >> kind >> name;
    if (kind == 'm') { double v; ls >> v; metaV[name] = v; inputNames.push_back(name); continue; }
    size_t off, n; ls >> off >> n;
    if ((off + n) * 4 > bytes) die("%s/model.bin is shorter than its index", dir.c_str());
    Tensor x; x.n = n; x.shape = {(int64_t)n}; x.segment = 0;
    if (kind == 'i') x.i32 = (int*)(buf + off * 4);
    else x.f32 = (float*)(buf + off * 4);
    if (t.count(name)) die("%s is in two places", name.c_str());
    t[name] = x;
    inputNames.push_back(name);
  }
}
void Model::unloadInput() {
  for (auto& n : inputNames) {
    auto it = t.find(n);
    if (it != t.end()) {
      if (it->second.f16) release(it->second.f16);     // (made on demand from the input's float32)
      t.erase(it);
    }
    metaV.erase(n);
  }
  inputNames.clear();
  for (void* b : inputBuffers) release(b);
  inputBuffers.clear();
}
}  // namespace mt
