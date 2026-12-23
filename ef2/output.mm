// A fold's files: the page's PDB records with these coordinates, and AlphaFold 3's confidence files beside them
// (<stem>_confidences.json, <stem>_summary_confidences.json) in cuda/af3's layout, so one reader takes every port's.
#include "ef2.h"
#include "../cpp/structure.h"   // (chainLabel: the job's chain ids)
#include <cmath>
#include <fstream>

void writePdb(const std::string& templatePath, const std::string& out, const std::vector<float>& x, const std::vector<float>* bfactor) {
  std::ifstream in(templatePath);
  if (!in) die("no %s (the featuriser writes it)", templatePath.c_str());
  FILE* f = mt::openOut(out);
  if (!f) die("cannot write %s", out.c_str());
  std::string line;
  while (std::getline(in, line)) {
    if ((line.rfind("ATOM", 0) == 0 || line.rfind("HETATM", 0) == 0) && line.size() >= 66) {
      int atom = (int)lround(atof(line.substr(30, 8).c_str())) * 1000 + (int)lround(atof(line.substr(38, 8).c_str()));
      if (atom < 0 || (size_t)atom * 3 + 2 >= x.size() || (bfactor && (size_t)atom >= bfactor->size())) {
        fclose(f);
        die("pdb.template atom index %d out of range for %zu atoms", atom, x.size() / 3);
      }
      char coords[64];
      snprintf(coords, sizeof coords, "%8.3f%8.3f%8.3f  1.00%6.2f", x[atom * 3], x[atom * 3 + 1], x[atom * 3 + 2],
               bfactor ? (*bfactor)[atom] : 0.0);
      line = line.substr(0, 30) + coords + line.substr(66);
    }
    fprintf(f, "%s\n", line.c_str());
  }
  fclose(f);
}

// Use full chain and component identities for mmCIF; PDB keeps its legacy layout.
void writeStructure(const std::string& dir, const std::string& out, const std::vector<float>& x,
                    const std::vector<float>& bfactor, int tokens) {
  if (!cifPath(out)) {
    writePdb(dir + "/pdb.template", out, x, &bfactor);
    return;
  }
  const std::string tpl = dir + "/pdb.template";
  std::ifstream in(tpl);
  if (!in) die("no %s (the featuriser writes it)", tpl.c_str());
  std::vector<float> slots;
  auto atoms = pdbAtoms(in, &slots);
  const int nAtoms = (int)(x.size() / 3);
  const int* a2t = M.hostI("atom_to_token");
  const int* asym = M.hostI("asym_id");
  const int* mol = M.has("mol_type") ? M.hostI("mol_type") : nullptr;
  int firstAsym = 0;
  if (tokens > 0) {
    firstAsym = asym[0];
    for (int t = 1; t < tokens; ++t) if (asym[t] < firstAsym) firstAsym = asym[t];
  }
  std::ifstream cf(dir + "/components.txt");
  std::map<int, std::string> components;
  for (int from, count; cf >> from >> count;) {
    std::string code;
    cf >> code;
    for (int k = 0; k < count; ++k) components[from + k] = code;
  }
  for (size_t i = 0; i < atoms.size(); ++i) {
    auto& a = atoms[i];
    const long slot = std::lround(slots[i * 3]) * 1000L + std::lround(slots[i * 3 + 1]);
    if (slot < 0 || slot >= nAtoms || (size_t)slot >= bfactor.size())
      die("pdb.template atom index %ld out of range for %d atoms", slot, nAtoms);
    a.slot = (size_t)slot;
    const int token = a2t[a.slot];
    if (token < 0 || token >= tokens)
      die("pdb.template atom %zu maps to token %d out of range for %d tokens", a.slot, token, tokens);
    a.chain = chainLabel(asym[token] - firstAsym + 1);
    a.molecule = mol ? mol[token] + 1 : 0;
    if (auto it = components.find(token); it != components.end()) a.comp = it->second;
  }
  try {
    writeCif(out, x, bfactor.data(), atoms, pdbLinks(tpl));
  } catch (const std::exception& e) {
    die("Error: %s", e.what());
  }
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
  const std::string stem = outStem(pdb);
  std::vector<int> asym(M.hostI("asym_id"), M.hostI("asym_id") + T), res(M.hostI("residue_index"), M.hostI("residue_index") + T);
  auto chainId = [](int a) { return chainLabel(a); };   // (the job's own ids: cpp/structure.h, as cuda/ef2's)
  bool chains = false; for (int t = 1; t < T; ++t) chains |= asym[t] != asym[0];
  int first = *std::min_element(asym.begin(), asym.end());
  FILE* f = mt::openOut(stem + "_confidences.json");
  if (!f) die("cannot write %s_confidences.json", stem.c_str());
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
  fclose(f);
  f = mt::openOut(stem + "_summary_confidences.json");
  if (!f) die("cannot write %s_summary_confidences.json", stem.c_str());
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
  fclose(f);
}

