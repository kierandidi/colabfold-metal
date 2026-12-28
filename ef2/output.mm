// A fold's files: the page's PDB records with these coordinates, and AlphaFold 3's confidence files beside them
// (<stem>_confidences.json, <stem>_summary_confidences.json) in cuda/af3's layout, so one reader takes every port's.
#include "ef2.h"
#include "../cpp/structure.h"   // (chainLabel: the job's chain ids)
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unistd.h>

static std::string CACHED_PDB_TEMPLATE_PATH, CACHED_PDB_TEMPLATE_TEXT;
static bool HAS_CACHED_PDB_TEMPLATE = false;

void cachePdbTemplate(const std::string& templatePath) {
  CACHED_PDB_TEMPLATE_PATH = templatePath;
  CACHED_PDB_TEMPLATE_TEXT.clear();
  HAS_CACHED_PDB_TEMPLATE = false;
  std::ifstream in(templatePath);
  if (in) {
    CACHED_PDB_TEMPLATE_TEXT.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    HAS_CACHED_PDB_TEMPLATE = true;
  }
}

static std::string formatPdb(const std::string& templatePath, const std::vector<float>& x, const std::vector<float>* bfactor) {
  std::istringstream cached;
  std::ifstream fileIn;
  std::istream* in = nullptr;
  if (HAS_CACHED_PDB_TEMPLATE && templatePath == CACHED_PDB_TEMPLATE_PATH) {
    cached.str(CACHED_PDB_TEMPLATE_TEXT);
    in = &cached;
  } else {
    fileIn.open(templatePath);
    if (!fileIn) die("no %s (the featuriser writes it)", templatePath.c_str());
    in = &fileIn;
  }
  std::string text;
  if (HAS_CACHED_PDB_TEMPLATE && templatePath == CACHED_PDB_TEMPLATE_PATH) text.reserve(CACHED_PDB_TEMPLATE_TEXT.size() + 64);
  std::string line;
  while (std::getline(*in, line)) {
    if ((line.rfind("ATOM", 0) == 0 || line.rfind("HETATM", 0) == 0) && line.size() >= 66) {
      double hiD = 0.0, loD = 0.0;
      if (!mt::parseTemplateField(line.substr(30, 8), hiD) ||
          !mt::parseTemplateField(line.substr(38, 8), loD))
        die("%s: invalid template atom index fields", templatePath.c_str());
      const int64_t atom64 = (int64_t)std::llround(hiD) * 1000LL + (int64_t)std::llround(loD);
      if (atom64 < 0 || (uint64_t)atom64 >= x.size() / 3 || (bfactor && (uint64_t)atom64 >= bfactor->size()))
        die("%s: atom index %lld out of range for %zu atoms", templatePath.c_str(), (long long)atom64, x.size() / 3);
      const size_t atom = (size_t)atom64;
      char coords[64];
      snprintf(coords, sizeof coords, "%8.3f%8.3f%8.3f  1.00%6.2f", x[atom * 3], x[atom * 3 + 1], x[atom * 3 + 2],
               bfactor ? (*bfactor)[atom] : 0.0);
      line = line.substr(0, 30) + coords + line.substr(66);
    }
    text += line;
    text += '\n';
  }
  return text;
}

void writePdb(const std::string& templatePath, const std::string& out, const std::vector<float>& x, const std::vector<float>* bfactor) {
  const std::string text = formatPdb(templatePath, x, bfactor);
  if (mt::isNullOutput(out)) return;
  FILE* f = mt::openOut(out);
  if (fwrite(text.data(), 1, text.size(), f) != text.size()) {
    fclose(f);
    die("cannot write %s", out.c_str());
  }
  mt::closeOut(f, out);
}

bool writePdbFrame(const std::string& templatePath, const std::string& out, const std::vector<float>& x) {
  const std::string text = formatPdb(templatePath, x, nullptr);
  const std::string tmp = out + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) return false;
  const bool ok = fwrite(text.data(), 1, text.size(), f) == text.size() && !ferror(f);
  const bool closed = fclose(f) == 0;
  if (!ok || !closed || rename(tmp.c_str(), out.c_str()) != 0) {
    unlink(tmp.c_str());
    return false;
  }
  return true;
}

// a square matrix as the confidence files write it: rows "[a, b, ...]" joined by ",\n  ", two decimals
static void appendMatrix2(std::string& j, const float* m, int L) {
  j.reserve(j.size() + (size_t)L * L * 7 + 16);
  j += "[";
  for (int i = 0; i < L; ++i) {
    j += i ? ",\n  [" : "[";
    for (int c = 0; c < L; ++c) {
      if (c) j += ", ";
      mt::appendJsonFloat(j, m[(size_t)i * L + c], "%.2f");
    }
    j += "]";
  }
  j += "]";
}
void writeConfidences(const std::string& pdb, int T, const Confidence& conf, const std::vector<float>& contacts) {
  if (T <= 0) die("ef2: writeConfidences: invalid token count T=%d", T);
  const std::string stem = outStem(pdb);
  std::vector<int> asym(M.hostI("asym_id"), M.hostI("asym_id") + T), res(M.hostI("residue_index"), M.hostI("residue_index") + T);
  auto chainId = [](int a) { return chainLabel(a); };   // (the job's own ids: cpp/structure.h, as cuda/ef2's)
  bool chains = false; for (int t = 1; t < T; ++t) chains |= asym[t] != asym[0];
  int first = *std::min_element(asym.begin(), asym.end());
  FILE* f = mt::openOut(stem + "_confidences.json");
  {
    std::string j = "{\"pae\": ";
    appendMatrix2(j, conf.pae.data(), T);
    if (!contacts.empty()) { j += ",\n \"contact_probs\": "; appendMatrix2(j, contacts.data(), T); }
    fwrite(j.data(), 1, j.size(), f);
  }
  fprintf(f, ",\n \"token_plddts\": [");
  for (int i = 0; i < T; ++i) { if (i) fputs(", ", f); mt::writeJsonFloat(f, 100.f * conf.plddtToken[i], "%.2f"); }
  fprintf(f, "],\n \"token_chain_ids\": [");
  for (int i = 0; i < T; ++i) fprintf(f, "%s\"%s\"", i ? ", " : "", chainId(asym[i] - first + 1).c_str());
  fprintf(f, "],\n \"token_res_ids\": [");
  for (int i = 0; i < T; ++i) fprintf(f, "%s%d", i ? ", " : "", res[i] + 1);
  fprintf(f, "]}\n");
  mt::closeOut(f, stem + "_confidences.json");
  f = mt::openOut(stem + "_summary_confidences.json");
  // the chain-level fields as cuda/ef2 writes them - AlphaFold 3's (ptm.h) - chains in asym id order
  auto num = [&](double v) { mt::writeJsonFloat(f, v, "%.4f"); };
  const int nc = (int)conf.chainPtm.size();
  fprintf(f, "{\"chain_ptm\": [");
  for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(conf.chainPtm[a]); }
  fprintf(f, "], ");
  if (nc > 1) {
    fprintf(f, "\"chain_iptm\": [");
    for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(conf.chainIptm[a]); }
    fprintf(f, "], ");
  }
  fprintf(f, "\"chain_pair_iptm\": [");
  for (int a = 0; a < nc; ++a) {
    fprintf(f, "%s[", a ? ", " : "");
    for (int b = 0; b < nc; ++b) { if (b) fprintf(f, ", "); num(conf.chainPair[(size_t)a * nc + b]); }
    fprintf(f, "]");
  }
  fprintf(f, "], \"ptm\": "); num(conf.ptm);
  fputs(", \"iptm\": ", f);
  if (chains) num(conf.iptm); else fputs("null", f);
  fputs(", \"mean_plddt\": ", f); mt::writeJsonFloat(f, 100.0 * conf.meanPlddt, "%.2f");
  fputs("}\n", f);
  mt::closeOut(f, stem + "_summary_confidences.json");
}

