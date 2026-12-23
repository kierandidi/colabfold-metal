// Host pieces every native port's driver shares: a file written whole, the frames' superposition, and the resident
// --serve mode the worker drives.
#pragma once
#include <climits>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace mt {
// strict CLI numeric parsers: reject empty, NaN/Inf, out-of-range, and trailing characters
bool parseStrictInt(const char* flag, const char* s, int minVal, int maxVal, int& out);
bool parseStrictU64(const char* flag, const char* s, uint64_t& out);
bool parseStrictDouble(const char* flag, const char* s, double minVal, bool inclusive, double& out);
bool parseScheduleSplit(const char* s, double& splitAt, int& splitAbove);
// written to <path>.tmp and renamed into place: a reader never sees part of it
void writeWhole(const std::string& path, const void* data, size_t bytes);
// --frames=<dir>: made (and its parents) where it is not there, refused by name where it cannot be (cuda/'s framesDirReady)
bool framesDirReady(const std::string& dir);
// --save-distogram's file: a float32 NumPy .npy (format 1.0, the header padded to 64 bytes), streamed - opened at
// <path>.tmp with its header, appended to, and renamed into place by closeNpy (cuda/af3's writeNpy, as a stream)
FILE* openNpy(const std::string& path, const std::vector<size_t>& shape);
void closeNpy(FILE* f, const std::string& path);
// each row of `bins` logits replaced by its softmax, max-shifted with the sum in double (cuda/af3's --save-distogram)
void softmaxRows(float* rows, size_t count, int bins);
// the rotation taking `moving` onto `fixed` (both centred, xyz triples), Horn's quaternion
void bestRotation(const std::vector<double>& moving, const std::vector<double>& fixed, double R[9]);
// --serve=<dir>: stay up, the weights resident, folding each <id>.job dropped there (its first line the input directory,
// then its flags a line); its output in <id>.log and its exit code in <id>.done. A job whose input is "quit" stops it.
// ...and a fatal error (die) inside a job writes that job's <id>.done with its code before the process ends - exit()
// could hang in teardown, and a client waited on a .done nobody wrote (cuda/'s lfExit, colabfold-cuda 354b8e6)
extern std::string SERVE_DONE_PATH;
void serveJobs(const char* port, const std::string& dir,
               const std::function<int(const std::string& input, const std::vector<std::string>& flags)>& fold);
}  // namespace mt
