// core/model.h: af3-any-model's blobs decoded on the device straight from their mapped shards, an input directory
// read into one buffer.
#include "model.h"
#include <set>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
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
  weightHeld -= x.n * (x.f32 && !x.madeF32 ? 4 : 2);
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
std::vector<std::string> Model::allZero(const std::function<bool(const std::string&)>& want) {
  std::vector<std::string> zero;
  bool synced = false;
  for (auto& [name, x] : t) {
    if (!x.n || retired.count(name) || (!x.f32 && !x.f16) || !want(name)) continue;
    if (!synced) { sync(); synced = true; }       // (the weights are decoded on the device)
    bool z = true;
    if (x.f32) { const float* p = (const float*)host(x.f32); for (size_t k = 0; k < x.n && z; ++k) z = p[k] == 0.f; }
    else { const uint16_t* p = (const uint16_t*)host(x.f16); for (size_t k = 0; k < x.n && z; ++k) z = (p[k] & 0x7fff) == 0; }
    if (z) zero.push_back(name);
  }
  return zero;
}
const float* Model::hostF(const std::string& name) { const float* p = f(name); sync(); return (const float*)host(p); }
const int* Model::hostI(const std::string& name) { const int* p = i(name); sync(); return (const int*)host(p); }
size_t Model::bundleWeightBytes(const std::string& prefix) const {
  const std::string p = prefix + "/";
  size_t bytes = 0;
  for (auto& [name, v] : t) {
    if (name.compare(0, p.size(), p)) continue;
    bytes += v.n * (v.madeF32 || !v.f32 ? 2 : 4);
  }
  return bytes;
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

// ---------------------------------------------------------------- the weight walk
namespace {
struct Src { std::string file; DecodeEntry e; std::vector<long long> shape; };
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
  if (mkdir(tmp.c_str(), 0755) != 0 && errno != EEXIST) {
    fclose(in);
    die("cannot create %s: %s", tmp.c_str(), strerror(errno));
  }
  const size_t SHARD = (size_t)256 << 20;
  std::vector<char> pending; std::vector<std::string> names; FILE* out = nullptr; size_t inShard = 0;
  void* ds = nullptr;
  auto cleanTmp = [&]() {
    if (out) { fclose(out); out = nullptr; }
    if (ds) { freeStream(ds); ds = nullptr; }
    if (in) { fclose(in); in = nullptr; }
    unlink((tmp + "/done").c_str());
    for (auto& nm : names) unlink((tmp + "/" + nm).c_str());
    rmdir(tmp.c_str());
  };
  auto emit = [&](bool all) {
    size_t at = 0;
    for (;;) {
      if (pending.size() - at < 20) break;
      int32_t h[5]; memcpy(h, pending.data() + at, 20);
      if (h[0] < 0 || h[1] < 0 || h[2] < 0 || h[3] < 0 ||
          h[0] > (1 << 24) || h[1] > (1 << 24) || h[2] > (1 << 24) || h[3] > 64) {
        cleanTmp();
        die("%s: a malformed record header", blob.c_str());
      }
      uint64_t hdr = 20ull + (uint64_t)h[0] + (uint64_t)h[1] + (uint64_t)h[2] + 4ull * (uint64_t)h[3];
      uint64_t len64 = hdr + (uint64_t)(uint32_t)h[4];
      if (len64 > SIZE_MAX) { cleanTmp(); die("%s: record too large", blob.c_str()); }
      size_t len = (size_t)len64;
      if (pending.size() - at < len) break;
      std::string nm(pending.data() + at + 20 + (size_t)h[0], (size_t)h[1]);
      bool scale = nm.size() > 9 && !nm.compare(nm.size() - 9, 9, "__q_scale");
      if (!out || (inShard > 0 && inShard + len > SHARD && !scale)) {
        if (out) {
          if (ferror(out) || fclose(out) != 0) { out = nullptr; cleanTmp(); die("cannot write %s", tmp.c_str()); }
          out = nullptr;
        }
        char file[16]; snprintf(file, sizeof file, "%03zu", names.size()); names.push_back(file);
        out = fopen((tmp + "/" + file).c_str(), "wb"); inShard = 0;
        if (!out) { cleanTmp(); die("cannot write %s/%s", tmp.c_str(), file); }
      }
      if (fwrite(pending.data() + at, 1, len, out) != len) { cleanTmp(); die("cannot write %s", tmp.c_str()); }
      inShard += len; at += len;
    }
    pending.erase(pending.begin(), pending.begin() + at);
    if (all && !pending.empty()) { cleanTmp(); die("%s: a truncated record", blob.c_str()); }
  };
  ds = create(); init(ds);
  std::vector<char> ib(1 << 20), ob(1 << 22);
  size_t got, last = 0;
  auto take = [&](ZIn& zi) {
    ZOut zo{ob.data(), ob.size(), 0};
    last = step(ds, &zo, &zi);
    if (isError(last)) { const char* msg = errName(last); cleanTmp(); die("%s: %s", blob.c_str(), msg); }
    pending.insert(pending.end(), ob.data(), ob.data() + zo.pos);
    if (pending.size() > ((size_t)64 << 20)) emit(false);
    return zo.pos;
  };
  while ((got = fread(ib.data(), 1, ib.size(), in)) > 0) { ZIn zi{ib.data(), got, 0}; while (zi.pos < zi.size) take(zi); }
  if (ferror(in)) { cleanTmp(); die("cannot read %s", blob.c_str()); }
  while (last != 0) { ZIn zi{nullptr, 0, 0}; if (take(zi) == 0) break; }
  freeStream(ds); ds = nullptr;
  fclose(in); in = nullptr;
  if (last != 0) { cleanTmp(); die("%s: a truncated stream", blob.c_str()); }
  emit(true);
  if (out) {
    if (ferror(out) || fclose(out) != 0) { out = nullptr; cleanTmp(); die("cannot write %s", tmp.c_str()); }
    out = nullptr;
  }
  { std::ofstream done(tmp + "/done"); for (auto& n : names) done << n << "\n";
    if (!done.flush() || !done) { cleanTmp(); die("cannot write %s/done", tmp.c_str()); } }
  if (rename(tmp.c_str(), dir.c_str())) { cleanTmp(); die("cannot write %s", dir.c_str()); }
  return listed();
}
// the one *.bin.zst a directory holds (refused when it holds none or several)
std::string findBlob(const std::string& dir) {
  struct stat st;
  const bool page = !stat((dir + "/manifest.json").c_str(), &st);
  std::vector<std::string> found;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) { std::string n = e->d_name; if (n.size() > 8 && n.compare(n.size() - 8, 8, ".bin.zst") == 0) found.push_back(n); }
    closedir(d);
  }
  if (found.size() != 1)
    die("%s holds %s%s", dir.c_str(), found.empty() ? "no *.bin.zst" : "more than one *.bin.zst",
        page ? " (a LocalFold bundle, which is no longer read: af3-any-model's files)" : "");
  return dir + "/" + found[0];
}
// a blob's companion <model>.lm.npz (af3-any-model's ESMFold2: the language-model shim beside the folding network) - stored
// float32 arrays, C or Fortran order - written once as one shard of records, scope "lm", in `<npz>.raw/000`
// (cuda/af3/src/common.cuh's npzShards, the same bytes)
std::vector<std::string> npzShards(const std::string& npz) {
  std::string dir = npz + ".raw", shard = dir + "/000";
  { std::ifstream done(dir + "/done"); if (done) return {shard}; }
  std::ifstream in(npz, std::ios::binary);
  if (!in) die("cannot read %s", npz.c_str());
  std::string z((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::string tmp;
  FILE* out = nullptr;
  auto fail = [&](const std::string& why) {
    if (out) { fclose(out); out = nullptr; }
    if (!tmp.empty()) {
      unlink((tmp + "/000").c_str());
      unlink((tmp + "/done").c_str());
      rmdir(tmp.c_str());
    }
    die("%s: %s", npz.c_str(), why.c_str());
  };
  auto need = [&](size_t at, size_t n) { if (at > z.size() || n > z.size() - at) fail("truncated archive"); };
  auto u16 = [&](size_t at) { need(at, 2); return (uint32_t)(uint8_t)z[at] | (uint32_t)(uint8_t)z[at + 1] << 8; };
  auto u32 = [&](size_t at) { need(at, 4); return u16(at) | u16(at + 2) << 16; };
  auto u64 = [&](size_t at) { need(at, 8); return (uint64_t)u32(at) | (uint64_t)u32(at + 4) << 32; };
  size_t eocd = z.rfind(std::string("PK\x05\x06", 4));
  if (z.size() < 22 || eocd == std::string::npos || eocd > z.size() - 22) fail("not a zip");
  uint64_t entries = u16(eocd + 10), cd = u32(eocd + 16);
  if (cd == 0xffffffffu || entries == 0xffff) {      // (zip64: the record the locator names)
    size_t loc = z.rfind(std::string("PK\x06\x07", 4));
    if (loc == std::string::npos || loc > z.size() - 20) fail("a zip64 archive with no locator");
    uint64_t e64 = u64(loc + 8);
    if (e64 > z.size() || z.size() - e64 < 56 || u32((size_t)e64) != 0x06064b50u) fail("a malformed zip64 archive");
    entries = u64((size_t)e64 + 32); cd = u64((size_t)e64 + 48);
  }
  if (cd > z.size() || entries > z.size() / 46) fail("a malformed central directory");
  tmp = dir + ".part." + std::to_string(getpid());
  if (mkdir(tmp.c_str(), 0755) != 0 && errno != EEXIST) fail("cannot create " + tmp);
  out = fopen((tmp + "/000").c_str(), "wb");
  if (!out) fail("cannot write " + tmp);
  auto put = [&](const void* p, size_t sz, size_t cnt) {
    if (cnt && fwrite(p, sz, cnt, out) != cnt) fail("cannot write " + tmp);
  };
  size_t at = (size_t)cd;
  for (uint64_t k = 0; k < entries; ++k) {
    need(at, 46);
    if (u32(at) != 0x02014b50u) fail("a malformed central directory");
    uint32_t method = u16(at + 10), nameLen = u16(at + 28), extraLen = u16(at + 30), commentLen = u16(at + 32);
    uint64_t csize = u32(at + 20), local = u32(at + 42);
    need(at + 46, (size_t)nameLen + (size_t)extraLen + (size_t)commentLen);
    std::string name = z.substr(at + 46, nameLen);
    size_t extraStart = at + 46 + nameLen, extraEnd = extraStart + extraLen;
    for (size_t e = extraStart; e + 4 <= extraEnd;) {     // (zip64 sizes and offset)
      uint32_t id = u16(e), len = u16(e + 2);
      if (len > extraEnd - (e + 4)) fail("a malformed extra field");
      size_t f = e + 4, fend = f + len;
      if (id == 1) {
        if (u32(at + 24) == 0xffffffffu) { if (f + 8 > fend) fail("a malformed zip64 extra field"); f += 8; }
        if (csize == 0xffffffffu) { if (f + 8 > fend) fail("a malformed zip64 extra field"); csize = u64(f); f += 8; }
        if (local == 0xffffffffu) { if (f + 8 > fend) fail("a malformed zip64 extra field"); local = u64(f); }
      }
      e = fend;
    }
    at += 46 + (size_t)nameLen + (size_t)extraLen + (size_t)commentLen;
    if (method != 0) fail(name + " is compressed");
    if (local > z.size() || z.size() - local < 30 || u32((size_t)local) != 0x04034b50u) fail(name + ": malformed local header");
    size_t lName = u16((size_t)local + 26), lExtra = u16((size_t)local + 28);
    need((size_t)local + 30, lName + lExtra);
    size_t data = (size_t)local + 30 + lName + lExtra;
    need(data, 10);
    if (z.compare(data, 6, "\x93NUMPY") != 0) fail(name + " is not a .npy");
    uint8_t ver = (uint8_t)z[data + 6];
    if (ver != 1 && ver != 2 && ver != 3) fail(name + ": unsupported .npy version");
    size_t hlen = ver == 1 ? u16(data + 8) : (need(data, 12), (size_t)u32(data + 8));
    size_t hstart = data + (ver == 1 ? 10 : 12);
    need(hstart, hlen);
    std::string h = z.substr(hstart, hlen);
    const bool fortran = h.find("'fortran_order': True") != std::string::npos;
    if (h.find("'descr': '<f4'") == std::string::npos || (!fortran && h.find("'fortran_order': False") == std::string::npos))
      fail(name + " is not little-endian float32: " + h);
    std::vector<int32_t> shape;
    { size_t a0 = h.find("'shape': ("), a1 = a0 == std::string::npos ? std::string::npos : h.find(')', a0 + 10);
      if (a0 == std::string::npos || a1 == std::string::npos) fail(name + ": malformed shape");
      std::stringstream ss(h.substr(a0 + 10, a1 - a0 - 10)); std::string d;
      while (std::getline(ss, d, ',')) {
        size_t p = d.find_first_not_of(" \t");
        if (p == std::string::npos) continue;
        d.erase(0, p);
        size_t q = d.find_last_not_of(" \t");
        if (q != std::string::npos) d.erase(q + 1);
        long long dim = -1;
        try { size_t used = 0; dim = std::stoll(d, &used); if (used != d.size()) dim = -1; }
        catch (...) { dim = -1; }
        if (dim < 0 || dim > INT32_MAX) fail(name + ": invalid shape dimension");
        shape.push_back((int32_t)dim);
      } }
    size_t n = 1;
    for (int32_t d : shape) {
      if (d > 0 && n > (UINT32_MAX / 4u) / (size_t)d) fail(name + ": shape overflow");
      n *= (size_t)d;
    }
    size_t payloadOff = hstart + hlen;
    if (payloadOff > z.size() || z.size() - payloadOff < 4 * n || (uint64_t)(4 * n) + (uint64_t)(payloadOff - data) != csize)
      fail(name + ": its size disagrees with its header");
    std::string key = name.size() > 4 && !name.compare(name.size() - 4, 4, ".npy") ? name.substr(0, name.size() - 4) : name;
    const std::string scope = "lm", dtype = "float32";
    int32_t rh[5] = {(int32_t)scope.size(), (int32_t)key.size(), (int32_t)dtype.size(), (int32_t)shape.size(), (int32_t)(uint32_t)(4 * n)};
    put(rh, 4, 5); put(scope.data(), 1, scope.size()); put(key.data(), 1, key.size());
    put(dtype.data(), 1, dtype.size()); put(shape.data(), 4, shape.size());
    if (!fortran) { put(z.data() + payloadOff, 1, 4 * n); continue; }
    // (a Fortran-order array - numpy writes a transposed view so - written in C order, as a blob's record is)
    std::vector<float> f(n), c(n);
    if (n) memcpy(f.data(), z.data() + payloadOff, 4 * n);
    std::vector<size_t> idx(shape.size(), 0);
    for (size_t e = 0; e < n; ++e) {
      size_t src = 0, stride = 1;
      for (size_t d = 0; d < shape.size(); ++d) { src += idx[d] * stride; stride *= (size_t)shape[d]; }
      c[e] = f[src];
      for (size_t d = shape.size(); d-- > 0;) { if (++idx[d] < (size_t)shape[d]) break; idx[d] = 0; }
    }
    put(c.data(), 4, n);
  }
  if (ferror(out) || fclose(out) != 0) { out = nullptr; fail("cannot write " + tmp); }
  out = nullptr;
  { std::ofstream done(tmp + "/done"); done << "000\n";
    if (!done.flush() || !done) fail("cannot write " + tmp + "/done"); }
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
    const size_t slash = blob.rfind('/');
    std::string dir = slash == std::string::npos ? "." : (slash == 0 ? "/" : blob.substr(0, slash));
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
    struct stat st;
    if (fstat(fileno(f), &st) != 0 || st.st_size < 0) { fclose(f); die("cannot stat %s", shard.c_str()); }
    const size_t fileSize = (size_t)st.st_size;
    size_t at = 0;
    for (;;) {
      int32_t h[5];
      size_t got = fread(h, 1, 20, f);
      if (got == 0 && !ferror(f)) break;
      if (got != 20) { fclose(f); die("%s: a truncated record", shard.c_str()); }
      if (h[0] < 0 || h[1] < 0 || h[2] < 0 || h[3] < 0 ||
          h[0] > (1 << 24) || h[1] > (1 << 24) || h[2] > (1 << 24) || h[3] > 64) {
        fclose(f);
        die("%s: a malformed record header", shard.c_str());
      }
      const size_t hdr = 20 + (size_t)h[0] + (size_t)h[1] + (size_t)h[2] + 4 * (size_t)h[3];
      const size_t payload = (size_t)(uint32_t)h[4];
      if (hdr > fileSize - at || payload > fileSize - at - hdr) {
        fclose(f);
        die("%s: a truncated record", shard.c_str());
      }
      std::string scope((size_t)h[0], 0), name((size_t)h[1], 0), dtype((size_t)h[2], 0);
      std::vector<int32_t> shape((size_t)h[3]);
      if (fread(scope.data(), 1, (size_t)h[0], f) != (size_t)h[0] ||
          fread(name.data(), 1, (size_t)h[1], f) != (size_t)h[1] ||
          fread(dtype.data(), 1, (size_t)h[2], f) != (size_t)h[2] ||
          fread(shape.data(), 4, (size_t)h[3], f) != (size_t)h[3]) {
        fclose(f);
        die("%s: a truncated record", shard.c_str());
      }
      for (int32_t d : shape) if (d < 0) { fclose(f); die("%s: negative shape dimension", shard.c_str()); }
      at += hdr;
      recs[scope + "/" + name] = {dtype, std::vector<long long>(shape.begin(), shape.end()), at, payload, shard};
      if (scope == "__meta__" && name == "__convention__") {
        size_t count = 1;
        for (int32_t d : shape) {
          if (d > 0 && count > SIZE_MAX / (size_t)d) { fclose(f); die("%s: shape overflow", shard.c_str()); }
          count *= (size_t)d;
        }
        if (dtype != "int32" || count != 1 || payload != 4) {
          fclose(f);
          die("%s: __meta__/__convention__ is %s with %zu element(s) in %zu bytes, not one int32", shard.c_str(), dtype.c_str(),
              count, payload);
        }
        int32_t v = 0;
        if (fread(&v, 4, 1, f) != 1) { fclose(f); die("%s: a truncated record", shard.c_str()); }
        if (convention) *convention = v;
      }
      at += payload;
      if (fseeko(f, (off_t)at, SEEK_SET) != 0) { fclose(f); die("%s: seek failed", shard.c_str()); }
    }
    fclose(f);
  }
  std::map<std::string, Src> out;
  for (auto& [name, r] : recs) {
    if (!name.compare(0, 9, "__meta__/")) continue;
    if (name.size() > 9 && !name.compare(name.size() - 9, 9, "__q_scale")) continue;
    Src x; x.e = {}; x.file = r.file; x.shape = r.shape;
    size_t n = 1;
    for (long long d : r.shape) {
      if (d < 0) die("%s: negative blob shape dimension %lld", name.c_str(), d);
      if (d > 0 && n > SIZE_MAX / (size_t)d) die("%s: blob shape overflows size_t", name.c_str());
      n *= (size_t)d;
    }
    x.e.n = n; x.e.src = r.offset;
    if (r.dtype == "float32") {
      if (n > SIZE_MAX / 4 || r.bytes < n * 4) die("%s: truncated float32 payload (%zu < %zu)", name.c_str(), r.bytes, n * 4);
      x.e.kind = 0;
    } else if (r.dtype == "float16") {
      if (n > SIZE_MAX / 2 || r.bytes < n * 2) die("%s: truncated float16 payload (%zu < %zu)", name.c_str(), r.bytes, n * 2);
      x.e.kind = 1;
    } else if (r.dtype == "uint16") {
      if (n > SIZE_MAX / 2 || r.bytes < n * 2) die("%s: truncated uint16 payload (%zu < %zu)", name.c_str(), r.bytes, n * 2);
      x.e.kind = 7;
    } else if (r.dtype == "int8") {
      auto sc = recs.find(name + "__q_scale");
      if (sc == recs.end() || sc->second.dtype != "float32" || r.shape.empty() || sc->second.file != r.file)
        die("%s: int8 with no float32 __q_scale beside it", name.c_str());
      const auto& ss = sc->second.shape;
      if ((ss.size() != 1 && ss.size() != 2) || ss.back() != r.shape.back()) die("%s: a __q_scale of an unknown layout", name.c_str());
      if (r.shape.back() <= 0 || r.shape.back() > UINT32_MAX) die("%s: invalid int8 block size %lld", name.c_str(), r.shape.back());
      if (ss.size() == 2 && (ss[0] <= 0 || ss[0] > UINT32_MAX)) die("%s: invalid __q_scale layout", name.c_str());
      if (r.bytes < n) die("%s: truncated int8 payload (%zu < %zu)", name.c_str(), r.bytes, n);
      size_t sn = (size_t)ss.back();
      if (ss.size() == 2) {
        if (sn > SIZE_MAX / (size_t)ss[0]) die("%s: __q_scale shape overflows size_t", name.c_str());
        sn *= (size_t)ss[0];
      }
      if (sn > SIZE_MAX / 4 || sc->second.bytes < sn * 4) die("%s: truncated __q_scale payload", name.c_str());
      x.e.kind = 6; x.e.scale = sc->second.offset; x.e.block = (uint)r.shape.back();
      x.e.zero = n / x.e.block; x.e.bits = ss.size() == 1 ? 1 : (uint)ss[0];
    } else die("%s: unsupported blob dtype %s", name.c_str(), r.dtype.c_str());
    out[name] = x;
  }
  return out;
}

std::map<std::string, Src> sources(const std::string& dir, int32_t* convention = nullptr) {
  return blobSources(findBlob(dir), convention);
}
// decode entries file by file, each shard mapped
void decodeAll(std::vector<std::pair<std::string, DecodeEntry>>& entries) {
  std::map<std::string, std::vector<DecodeEntry>> byFile;
  for (auto& [f, e] : entries) byFile[f].push_back(e);
  for (auto& [file, list] : byFile) {
    size_t n;
    void* raw = mapFile(file, &n);
    for (size_t t0 = 0; t0 < list.size(); t0 += 65535) {
      size_t cnt = std::min<size_t>(65535, list.size() - t0);
      DecodeEntry* table = uploadNew(list.data() + t0, cnt);
      DecodeArgs a{(const uchar*)raw, table};
      dispatch("lf_decode", &a, sizeof a, Grid{64, (uint32_t)cnt, 1}, 256, 0, "blob decode");
      release(table);
    }
    unmapFile(raw);
  }
}
}  // namespace

std::string Model::blobPath(const std::string& dir) { return findBlob(dir); }
const Model::Int8Matrix& Model::int8(const std::string& name) const {
  auto it = int8s.find(name);
  if (it == int8s.end()) die("no resident int8 matrix %s", name.c_str());
  return it->second;
}
void Model::loadBlobResident(const std::string& dir, const std::string& prefix, const std::string& residentPrefix) {
  std::map<std::string, Src> src = blobSources(findBlob(dir));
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
std::map<std::string, std::vector<long long>> Model::bundleShapes(const std::string& dir, bool forWalk) {
  std::map<std::string, std::vector<long long>> out;
  int32_t convention = 0;
  for (auto& [n, s] : sources(dir, &convention)) out[n] = s.shape;
  // 🔴 THE CONVENTION RECORD NAMED TO A WEIGHT WALK (colabfold-cuda a661091): af3_weights.h reads its presence as a blob
  // converted at af3-any-model's convention 3 or later, whose chai-1 confidence single->pair halves are stored straight,
  // and its absence as an older blob's crossed halves. blobSources leaves every __meta__ record out, so the walk saw
  // none and "uncrossed" any blob stamped 3 or later - its two projections swapped (on CUDA, PAE up to 0.3 A against
  // the same weights stored with no record)
  if (forWalk && convention >= 3) out["__meta__/__convention__"] = {1};
  return out;
}

void Model::loadBundleWalk(const std::string& dir, const std::vector<std::string>& lines,
                           const std::function<bool(const std::string&, size_t)>& asHalf,
                           const std::function<bool(const std::string&)>& own) {
  std::map<std::string, Src> src = sources(dir);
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
    if (kind == 'b') {
      std::string from; size_t first, n; in >> from >> first >> n;
      auto it = src.find(from);
      if (it == src.end() || first > it->second.e.n || n > it->second.e.n - first)
        die("the weight walk: %s does not hold [%zu, +%zu) of %s", dir.c_str(), first, n, from.c_str());
      Target& t = target(name, n); t.kind = 'b'; t.from = from; t.first = first;
    } else if (kind == 'z') { size_t n; in >> n; target(name, n).kind = 'z'; }
    else if (kind == 'c') {
      size_t n; in >> n; Target& t = target(name, n); t.kind = 'c'; t.consts.resize(n);
      for (size_t k = 0; k < n; ++k) in >> t.consts[k];
    } else if (kind == 'I') {      // (int32 literals, kept as their bits - an `i` part's layout - never staged in half)
      size_t n; in >> n; Target& t = target(name, n); t.kind = 'c'; t.isInt = true; t.consts.resize(n);
      for (size_t k = 0; k < n; ++k) { int32_t v; in >> v; memcpy(&t.consts[k], &v, 4); }
      if (in.fail()) die("the weight walk: a malformed I line for %s", name.c_str());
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
        if (!src.count(p.from[q])) die("the weight walk: %s has no %s", dir.c_str(), p.from[q].c_str());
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
    DecodeEntry e = s.e; e.dst = (u64)dst; e.first = first; e.n = n; e.out16 = 0;
    entries.push_back({s.file, e});
  };
  for (auto& [name, at] : scratchAt) decodeInto(src[name], scratchBase + at, 0, src[name].e.n);
  for (auto& t : targets) {
    if (t.kind != 'b') continue;
    if (!t.half) { decodeInto(src[t.from], t.owned ? (float*)t.own : base32 + t.at, t.first, t.n); continue; }
    // straight into float16: the slice rounded once
    const Src& sr = src[t.from];
    DecodeEntry e = sr.e; e.dst = (u64)(t.owned ? (half*)t.own : base16 + t.at); e.first = t.first; e.n = t.n; e.out16 = 1;
    entries.push_back({sr.file, e});
  }
  decodeAll(entries);
  // zeros (the allocations are zeroed), literal values, and the parts
  for (auto& t : targets) if (t.kind == 'c') upload(dstOf(t), t.consts.data(), t.n * 4);
  std::vector<GatherPart> parts;
  for (auto& t : targets)
    for (auto& p : t.parts) {
      GatherPart g{}; g.dst = (u64)(dstOf(t) + p.dst); g.rank = p.rank; g.op = p.op; g.n = 1;
      for (int k = 0; k < p.rank; ++k) {
        if (p.dims[k] < 0) die("the weight walk: negative view dim for %s", t.name.c_str());
        if (p.dims[k] > 0 && g.n > UINT64_MAX / (uint64_t)p.dims[k])
          die("the weight walk: view dims overflow for %s", t.name.c_str());
        g.dims[k] = p.dims[k]; g.n *= (uint64_t)p.dims[k]; g.ds[k] = p.ds[k]; g.s0[k] = p.s[0][k]; g.s1[k] = p.s[1][k];
      }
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
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 0) { close(fd); die("cannot stat %s/model.bin", dir.c_str()); }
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
    if (!ls || off > bytes / 4 || n > bytes / 4 - off) die("%s/model.bin is shorter than its index", dir.c_str());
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
