// What the parts of the analysis manager share (docs/RISK.md V1204): its warnings, its units and functions, the names of its files, the description of an axis and the
// state with the messages of /analysis/verbose. The words and the places that a warning names are those of Geant4 11.1.1.
#pragma once
#include <cmath>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>
#include "g4/G4Exception.hh"
#include "g4/G4Refusal.hh"
#include "g4/G4Threading.hh"
#include "g4/G4Types.hh"
#include "g4/G4UnitsTable.hh"
#include "g4/G4ios.hh"

enum class G4AnalysisOutput { kCsv, kHdf5, kRoot, kXml, kNone };
enum class G4BinScheme { kLinear, kLog, kUser };
using G4Fcn = G4double (*)(G4double);
inline G4double G4FcnIdentity(G4double v) { return v; }

namespace G4Analysis {

constexpr G4int kX{0}, kY{1}, kZ{2};
constexpr G4int kInvalidId{-1};
constexpr G4int kVL0{0}, kVL1{1}, kVL2{2}, kVL3{3}, kVL4{4};

inline void Warn(const G4String& message, std::string_view in_class, std::string_view in_function) {
  const std::string source = std::string(in_class) + "::" + std::string(in_function);
  G4Exception(source.c_str(), "Analysis_W001", JustWarning, message.c_str());
}

inline G4double GetUnitValue(const G4String& unit) {
  const G4double v = unit == "none" ? 1. : G4UnitDefinition::GetValueOf(unit);
  return v == 0. ? 1. : v;
}

inline G4Fcn GetFunction(const G4String& name) {
  if (name == "none") { return G4FcnIdentity; }
  if (name == "log") { return static_cast<G4Fcn>(std::log); }
  if (name == "log10") { return static_cast<G4Fcn>(std::log10); }
  if (name == "exp") { return static_cast<G4Fcn>(std::exp); }
  Warn("\"" + name + "\" function is not supported.\nNo function will be applied to histogram values.", "G4Analysis", "GetFunction");
  return G4FcnIdentity;
}

inline G4BinScheme GetBinScheme(const G4String& name) {
  if (name == "linear") { return G4BinScheme::kLinear; }
  if (name == "log") { return G4BinScheme::kLog; }
  if (name == "user") { return G4BinScheme::kUser; }
  Warn("\"" + name + "\" binning scheme is not supported.\nLinear binning will be applied.", "G4Analysis", "GetBinScheme");
  return G4BinScheme::kLinear;
}

/// The words of a command's line; one in quotes may have blanks.
inline void Tokenize(const G4String& line, std::vector<G4String>& tokens) {
  std::size_t at = 0, end = 0;
  do {
    while (at < line.size() && line[at] == ' ') { ++at; }
    G4String token;
    if (at < line.size() && line[at] == '"') {
      end = line.find('"', at + 1);
      if (end == std::string::npos) { end = line.size(); }
      token = line.substr(at + 1, end - 1 - at);
      ++end;
    } else {
      end = line.find(' ', at);
      if (end == std::string::npos) { end = line.size(); }
      token = line.substr(at < line.size() ? at : line.size(), end - at);
    }
    if (!token.empty()) { tokens.push_back(token); }
    at = end + 1;
  } while (end < line.size());
}

inline G4AnalysisOutput GetOutput(const G4String& name, G4bool warn = true) {
  if (name == "csv") { return G4AnalysisOutput::kCsv; }
  if (name == "hdf5") { return G4AnalysisOutput::kHdf5; }
  if (name == "root") { return G4AnalysisOutput::kRoot; }
  if (name == "xml") { return G4AnalysisOutput::kXml; }
  if (name != "none" && warn) { Warn("\"" + name + "\" output type is not supported.", "G4Analysis", "GetOutput"); }
  return G4AnalysisOutput::kNone;
}
inline G4String GetOutputName(G4AnalysisOutput o) {
  switch (o) {
    case G4AnalysisOutput::kCsv: return "csv";
    case G4AnalysisOutput::kHdf5: return "hdf5";
    case G4AnalysisOutput::kRoot: return "root";
    case G4AnalysisOutput::kXml: return "xml";
    default: return "none";
  }
}

inline G4String GetBaseName(const G4String& file) {
  const std::filesystem::path p(file);
  return p.has_parent_path() ? p.parent_path().string() + "/" + p.stem().string() : p.stem().string();
}
inline G4String GetExtension(const G4String& file, const G4String& otherwise = "") {
  const std::filesystem::path p(file);
  return p.has_extension() ? p.extension().string().substr(1) : otherwise;
}
/// @p file with @p added between its name and its extension, which is @p type for a file without one. @param cycle counts the calls of Write() since the file was opened
inline G4String GetNameWith(const G4String& file, const G4String& type, const G4String& added, G4int cycle = 0) {
  const G4String extension = GetExtension(file, type);
  return GetBaseName(file) + added + (cycle > 0 ? "_v" + std::to_string(cycle) : "") + (extension.empty() ? "" : "." + extension);
}

inline std::string ToString(const std::string& v) { return v; }
template <typename T>
std::string ToString(const T& v) { return std::to_string(v); }

/// "h1", "p2" and so on, from the name of the histogram's class.
template <typename HT>
const G4String& GetHnType() { static const G4String s = HT::s_class().substr(14, 2); return s; }
template <typename HT>
G4bool IsProfile() { return GetHnType<HT>()[0] == 'p'; }

}  // namespace G4Analysis

/// The state that all parts read, and the messages of /analysis/verbose: 1 for files, 4 for every call.
class G4AnalysisManagerState {
 public:
  explicit G4AnalysisManagerState(const G4String& type) : type_(type) {}
  G4AnalysisManagerState(const G4AnalysisManagerState&) = delete;
  G4AnalysisManagerState& operator=(const G4AnalysisManagerState&) = delete;

  void Message(G4int level, const G4String& action, const G4String& object, const G4String& name = "", G4bool success = true) const {
    if (verbose_ < level) { return; }
    static const char* const before[] = {"", "", "done ", "going to "};
    G4cout << "... " << before[level - 1] << action << " " << object;
    if (!name.empty()) { G4cout << " : " << name; }
    G4cout << (!success ? " has failed" : level <= 2 ? " - done" : " ") << G4endl;
  }

  const G4String& GetType() const { return type_; }
  G4bool GetIsMaster() const { return true; }
  G4bool GetIsActivation() const { return activation_; }
  G4int GetVerboseLevel() const { return verbose_; }
  G4bool IsVerbose(G4int level) const { return verbose_ == level; }
  G4int GetCompressionLevel() const { return compression_; }
  G4int GetCycle() const { return cycle_; }

  void SetIsActivation(G4bool on) { activation_ = on; }
  void SetCompressionLevel(G4int level) { compression_ = level; }
  void SetVerboseLevel(G4int level) {
    if (level < 0) { return G4Analysis::Warn("Cannot set value < 0", "G4AnalysisManagerState", "SetVerboseLevel"); }
    verbose_ = level;
  }
  void IncrementCycle() { ++cycle_; }
  void ResetCycle() { cycle_ = 0; }

 private:
  G4String type_;
  G4bool activation_ = false;
  G4int verbose_ = 0, compression_ = 1, cycle_ = 0;
};

/// The bins of one axis as the program gives them, before unit and function.
struct G4HnDimension {
  G4HnDimension() = default;
  G4HnDimension(G4int n, G4double lo, G4double hi) : fNBins(n), fMinValue(lo), fMaxValue(hi) {}
  G4HnDimension(const std::vector<G4double>& edges) : fEdges(edges) {}  // NOLINT: as in Geant4, a list of edges is a dimension
  G4int fNBins{0};
  G4double fMinValue{0.}, fMaxValue{0.};
  std::vector<G4double> fEdges;
};

/// The unit, the function and the kind of the bins of one axis.
struct G4HnDimensionInformation {
  G4HnDimensionInformation() : G4HnDimensionInformation("none", "none") {}
  G4HnDimensionInformation(const G4String& unit, const G4String& fcn, const G4String& scheme = "linear")
      : fUnitName(unit), fFcnName(fcn), fBinSchemeName(scheme), fUnit(G4Analysis::GetUnitValue(unit)), fFcn(G4Analysis::GetFunction(fcn)),
        fBinScheme(G4Analysis::GetBinScheme(scheme)) {}
  G4String fUnitName, fFcnName, fBinSchemeName;
  G4double fUnit;
  G4Fcn fFcn;
  G4BinScheme fBinScheme;
};

namespace G4Analysis {

/// The bins in the axis' own numbers, and the edges of all bins, which are needed when another axis of the same histogram is logarithmic. Each edge is the one before plus a
/// width or times a factor, as in 11.1.1: the last one is not exactly the maximum.
inline void Update(G4HnDimension& bins, const G4HnDimensionInformation& info) {
  if (info.fBinScheme == G4BinScheme::kUser) {
    for (G4double& e : bins.fEdges) { e = info.fFcn(e / info.fUnit); }
    return;
  }
  const G4bool linear = info.fBinScheme == G4BinScheme::kLinear;
  const G4double lo = bins.fMinValue / info.fUnit, hi = bins.fMaxValue / info.fUnit;
  const G4double by = linear ? (info.fFcn(hi) - info.fFcn(lo)) / bins.fNBins : std::pow(10, (std::log10(hi) - std::log10(lo)) / bins.fNBins);
  G4double edge = linear ? info.fFcn(lo) : lo;
  while (static_cast<G4int>(bins.fEdges.size()) <= bins.fNBins) {
    bins.fEdges.push_back(edge);
    linear ? edge += by : edge *= by;
  }
  if (linear) {
    bins.fMinValue = info.fFcn(lo);
    bins.fMaxValue = info.fFcn(hi);
  }
}
inline void UpdateValues(G4HnDimension& bins, const G4HnDimensionInformation& info) {
  bins.fMinValue = info.fFcn(bins.fMinValue / info.fUnit);
  bins.fMaxValue = info.fFcn(bins.fMaxValue / info.fUnit);
}

/// 11.1.1 FAULT, copied: a list of edges has no minimum and maximum, so it is refused here for "min >= max". CreateH1(name, title, edges) and its like give no histogram there
/// either, only this warning and the id -1.
inline G4bool CheckDimension(unsigned idim, const G4HnDimension& bins, const G4HnDimensionInformation& info) {
  G4bool good = true;
  const G4String axis(1, "xyz"[idim]);
  const auto bad = [&](const G4String& what) {
    Warn(what, "G4Analysis", "CheckDimension");
    good = false;
  };
  if (bins.fNBins <= 0 && info.fBinScheme != G4BinScheme::kUser) { bad("Illegal value of number of " + axis + " bins: nbins <= 0."); }
  if (bins.fEdges.empty() && info.fBinScheme == G4BinScheme::kUser) { bad("Illegal value of number of " + axis + " edges vector size"); }
  if (bins.fMaxValue <= bins.fMinValue) { bad("Illegal value of " + axis + " (min >= max)"); }
  if (info.fFcnName != "none" && info.fBinScheme != G4BinScheme::kLinear) { bad("Combining  " + axis + " Function and Binning scheme is not supported."); }
  if ((info.fBinScheme == G4BinScheme::kLog || info.fFcnName == "log" || info.fFcnName == "log10") && bins.fMinValue == 0) {
    bad("Illegal value of " + axis + " (min = 0) with logarithmic function or binning");
  }
  return good;
}
inline G4bool CheckMinMax(G4double lo, G4double hi) {
  if ((lo == 0. && hi == 0.) || hi > lo) { return true; }
  Warn("Illegal value of (minValue >= maxMaxValue)", "G4Analysis", "CheckMinMax");
  return false;
}

}  // namespace G4Analysis
