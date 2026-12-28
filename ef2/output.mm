// A fold's files: the page's PDB records with these coordinates, and AlphaFold 3's confidence files beside them
// (<stem>_confidences.json, <stem>_summary_confidences.json) in cuda/af3's layout, so one reader takes every port's.
#include "ef2.h"
#include "../cpp/structure.h"   // (chainLabel: the job's chain ids)
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>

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

void writePdb(const std::string& templatePath, const std::string& out, const std::vector<float>& x, const std::vector<float>* bfactor) {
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
  FILE* f = mt::openOut(out);
  std::string line;
  while (std::getline(*in, line)) {
    if ((line.rfind("ATOM", 0) == 0 || line.rfind("HETATM", 0) == 0) && line.size() >= 66) {
      char* e1 = nullptr; char* e2 = nullptr;
      const double hiD = std::strtod(line.substr(30, 8).c_str(), &e1);
      const double loD = std::strtod(line.substr(38, 8).c_str(), &e2);
      if (e1 == nullptr || e2 == nullptr || !std::isfinite(hiD) || !std::isfinite(loD) ||
          std::fabs(hiD) > 1e9 || std::fabs(loD) > 1e9) {
        fclose(f);
        die("%s: invalid template atom index fields", templatePath.c_str());
      }
      const int64_t atom64 = (int64_t)std::llround(hiD) * 1000LL + (int64_t)std::llround(loD);
      if (atom64 < 0 || (uint64_t)atom64 >= x.size() / 3 || (bfactor && (uint64_t)atom64 >= bfactor->size())) {
        fclose(f);
        die("%s: atom index %lld out of range for %zu atoms", templatePath.c_str(), (long long)atom64, x.size() / 3);
      }
      const size_t atom = (size_t)atom64;
      char coords[64];
      snprintf(coords, sizeof coords, "%8.3f%8.3f%8.3f  1.00%6.2f", x[atom * 3], x[atom * 3 + 1], x[atom * 3 + 2],
               bfactor ? (*bfactor)[atom] : 0.0);
      line = line.substr(0, 30) + coords + line.substr(66);
    }
    fprintf(f, "%s\n", line.c_str());
  }
  mt::closeOut(f, out);
}

// a square matrix as the confidence files write it: rows "[a, b, ...]" joined by ",\n  ", two decimals
static void appendMatrix2(std::string& j, const float* m, int L) {
  j.reserve(j.size() + (size_t)L * L * 7 + 16);
  j += "[";
  for (int i = 0; i < L; ++i) {
    j += i ? ",\n  [" : "[";
    for (int c = 0; c < L; ++c) {
      if (c) j += ", ";
      char b[32]; int n = snprintf(b, sizeof b, "%.2f", m[(size_t)i * L + c]); j.append(b, n);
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
  for (int i = 0; i < T; ++i) fprintf(f, "%s%.2f", i ? ", " : "", 100.f * conf.plddtToken[i]);
  fprintf(f, "],\n \"token_chain_ids\": [");
  for (int i = 0; i < T; ++i) fprintf(f, "%s\"%s\"", i ? ", " : "", chainId(asym[i] - first + 1).c_str());
  fprintf(f, "],\n \"token_res_ids\": [");
  for (int i = 0; i < T; ++i) fprintf(f, "%s%d", i ? ", " : "", res[i] + 1);
  fprintf(f, "]}\n");
  mt::closeOut(f, stem + "_confidences.json");
  f = mt::openOut(stem + "_summary_confidences.json");
  // the chain-level fields as cuda/ef2 writes them - AlphaFold 3's (ptm.h) - chains in asym id order
  auto num = [&](double v) { if (std::isfinite(v)) fprintf(f, "%.4f", v); else fprintf(f, "null"); };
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
  fprintf(f, "], ");
  if (chains) fprintf(f, "\"ptm\": %.4f, \"iptm\": %.4f, \"mean_plddt\": %.2f}\n", conf.ptm, conf.iptm, 100 * conf.meanPlddt);
  else fprintf(f, "\"ptm\": %.4f, \"iptm\": null, \"mean_plddt\": %.2f}\n", conf.ptm, 100 * conf.meanPlddt);
  mt::closeOut(f, stem + "_summary_confidences.json");
}

