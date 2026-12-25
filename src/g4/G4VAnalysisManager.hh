// The analysis manager of a Geant4 program: histograms, profiles and ntuples, their /analysis/ commands and the csv files they end in (docs/RISK.md V1204).
//
// The files are those of Geant4 11.1.1, byte for byte: tests/test_analysis.cu runs one program with both and compares them. There is one thread, so an ntuple's file has the
// name that a sequential Geant4 gives it (x_nt_name.csv and not x_nt_name_t0.csv).
//
// NOT HERE, each refused by name: root, xml and hdf5 files, and drawing into a postscript file. SetDefaultFileType("root") itself is taken, and refused is the moment when a
// file is to be opened: that is before the run computes anything, and a macro can still say /analysis/setDefaultFileType csv for a program that asks for root.
//
// 11.1.1 FAULTS, copied since a program meets them there too:
//  - CreateH1 and its like with a list of edges give the id -1 and a warning (CheckDimension in G4AnalysisUtilities.hh).
//  - /analysis/h2/setX and setY (and those of the other kinds) keep the bins that they read in one place and use those of another, which are empty: a warning, and the
//    histogram stays as it was. /analysis/h2/set works.
//  - /analysis/ntuple/setActivationToAll switches the activation of the whole manager on, and /analysis/ntuple/setFileNameToAll renames the manager's file.
//  - Scaling a profile leaves the sums of its squared values.
#pragma once
#include "g4/G4AnalysisHns.hh"
#include "g4/G4AnalysisNtuples.hh"

class G4VAnalysisManager {
 public:
  virtual ~G4VAnalysisManager() = default;
  G4VAnalysisManager(const G4VAnalysisManager&) = delete;
  G4VAnalysisManager& operator=(const G4VAnalysisManager&) = delete;

  // --- files
  /// Does nothing when a file is open. Without a name it takes that of SetFileName().
  G4bool OpenFile(const G4String& file = "") {
    if (IsOpenFile()) { return true; }
    if (!file.empty()) { return OpenFileImpl(file); }
    if (GetFileName().empty()) {
      G4Analysis::Warn("Cannot open file. File name is not defined.", "G4VAnalysisManager", "OpenFile");
      return false;
    }
    return OpenFileImpl(GetFileName());
  }
  /// Every histogram gets its file; at the second and later calls another one with _v1, _v2 and so on.
  G4bool Write() {
    fState.Message(G4Analysis::kVL4, "write", "files");
    files_.OpenFiles();
    G4bool good = h1_.WriteAll();
    good &= h2_.WriteAll();
    good &= h3_.WriteAll();
    good &= p1_.WriteAll();
    good &= p2_.WriteAll();
    good &= ntuples_.Write();
    good &= files_.WriteFiles();
    if (IsAscii()) { good &= WriteAscii(); }
    fState.Message(G4Analysis::kVL3, "write", "files", "", good);
    fState.IncrementCycle();
    return good;
  }
  /// Closes the files, deletes those that got nothing and empties the histograms.
  G4bool CloseFile(G4bool reset = true) {
    fState.Message(G4Analysis::kVL4, "close", "files");
    G4bool good = files_.CloseFiles();
    if (!files_.DeleteEmptyFiles()) {
      G4Analysis::Warn("Deleting empty files failed", "G4ToolsAnalysisManager", "CloseFileImpl");
      good = false;
    }
    if (reset) { good &= Reset(); }
    fState.Message(G4Analysis::kVL3, "close", "files", "", good);
    fState.ResetCycle();
    ntuples_.SetNewCycle(false);
    return good;
  }
  G4bool Reset() {
    ntuples_.SetNewCycle(true);
    fState.Message(G4Analysis::kVL4, "reset", "");
    h1_.Reset();
    h2_.Reset();
    h3_.Reset();
    p1_.Reset();
    p2_.Reset();
    ntuples_.Reset();
    fState.Message(G4Analysis::kVL3, "reset", "");
    return true;
  }
  void Clear() {
    fState.Message(G4Analysis::kVL4, "clear", "all data");
    h1_.Clear();
    h2_.Clear();
    h3_.Clear();
    p1_.Clear();
    p2_.Clear();
    ntuples_.Clear();
    files_.Clear();
    fState.Message(G4Analysis::kVL1, "clear", "all data");
  }
  [[noreturn]] G4bool Plot() { g4gpu::g4::Refuse("Plot() of the analysis manager", "Histograms are not drawn into a postscript file here. The csv files have their bins."); }
  G4bool IsOpenFile() const { return files_.IsOpenFile(); }

  G4bool SetFileName(const G4String& file) { return files_.SetFileName(file); }
  G4bool SetHistoDirectoryName(const G4String& dir) { return files_.SetHistoDirectoryName(dir); }
  G4bool SetNtupleDirectoryName(const G4String& dir) { return files_.SetNtupleDirectoryName(dir); }
  void SetCompressionLevel(G4int level) { fState.SetCompressionLevel(level); }  // a csv file is not compressed
  G4String GetFileName() const { return files_.GetFileName(); }
  G4String GetHistoDirectoryName() const { return files_.GetHistoDirectoryName(); }
  G4String GetNtupleDirectoryName() const { return files_.GetNtupleDirectoryName(); }
  G4int GetCompressionLevel() const { return fState.GetCompressionLevel(); }

  // --- histograms
  using Edges = std::vector<G4double>;
  using Name = const G4String&;
  G4int CreateH1(Name name, Name title, G4int n, G4double lo, G4double hi, Name unit = "none", Name fcn = "none", Name scheme = "linear") {
    return h1_.Create(name, title, {Bins(n, lo, hi)}, {Info(unit, fcn, scheme)});
  }
  G4int CreateH1(Name name, Name title, const Edges& edges, Name unit = "none", Name fcn = "none") {
    return h1_.Create(name, title, {Bins(edges)}, {Info(unit, fcn, "user")});
  }
  G4bool SetH1(G4int id, G4int n, G4double lo, G4double hi, Name unit = "none", Name fcn = "none", Name scheme = "linear") {
    return h1_.Set(id, {Bins(n, lo, hi)}, {Info(unit, fcn, scheme)});
  }
  G4bool SetH1(G4int id, const Edges& edges, Name unit = "none", Name fcn = "none") { return h1_.Set(id, {Bins(edges)}, {Info(unit, fcn, "user")}); }

  G4int CreateH2(Name name, Name title, G4int nx, G4double xlo, G4double xhi, G4int ny, G4double ylo, G4double yhi, Name xunit = "none", Name yunit = "none",
                 Name xfcn = "none", Name yfcn = "none", Name xscheme = "linear", Name yscheme = "linear") {
    return h2_.Create(name, title, {Bins(nx, xlo, xhi), Bins(ny, ylo, yhi)}, {Info(xunit, xfcn, xscheme), Info(yunit, yfcn, yscheme)});
  }
  G4int CreateH2(Name name, Name title, const Edges& x, const Edges& y, Name xunit = "none", Name yunit = "none", Name xfcn = "none", Name yfcn = "none") {
    return h2_.Create(name, title, {Bins(x), Bins(y)}, {Info(xunit, xfcn, "user"), Info(yunit, yfcn, "user")});
  }
  G4bool SetH2(G4int id, G4int nx, G4double xlo, G4double xhi, G4int ny, G4double ylo, G4double yhi, Name xunit = "none", Name yunit = "none", Name xfcn = "none",
               Name yfcn = "none", Name xscheme = "linear", Name yscheme = "linear") {
    return h2_.Set(id, {Bins(nx, xlo, xhi), Bins(ny, ylo, yhi)}, {Info(xunit, xfcn, xscheme), Info(yunit, yfcn, yscheme)});
  }
  G4bool SetH2(G4int id, const Edges& x, const Edges& y, Name xunit = "none", Name yunit = "none", Name xfcn = "none", Name yfcn = "none") {
    return h2_.Set(id, {Bins(x), Bins(y)}, {Info(xunit, xfcn, "user"), Info(yunit, yfcn, "user")});
  }

  G4int CreateH3(Name name, Name title, G4int nx, G4double xlo, G4double xhi, G4int ny, G4double ylo, G4double yhi, G4int nz, G4double zlo, G4double zhi, Name xunit = "none",
                 Name yunit = "none", Name zunit = "none", Name xfcn = "none", Name yfcn = "none", Name zfcn = "none", Name xscheme = "linear", Name yscheme = "linear",
                 Name zscheme = "linear") {
    return h3_.Create(name, title, {Bins(nx, xlo, xhi), Bins(ny, ylo, yhi), Bins(nz, zlo, zhi)},
                      {Info(xunit, xfcn, xscheme), Info(yunit, yfcn, yscheme), Info(zunit, zfcn, zscheme)});
  }
  G4int CreateH3(Name name, Name title, const Edges& x, const Edges& y, const Edges& z, Name xunit = "none", Name yunit = "none", Name zunit = "none", Name xfcn = "none",
                 Name yfcn = "none", Name zfcn = "none") {
    return h3_.Create(name, title, {Bins(x), Bins(y), Bins(z)}, {Info(xunit, xfcn, "user"), Info(yunit, yfcn, "user"), Info(zunit, zfcn, "user")});
  }
  G4bool SetH3(G4int id, G4int nx, G4double xlo, G4double xhi, G4int ny, G4double ylo, G4double yhi, G4int nz, G4double zlo, G4double zhi, Name xunit = "none",
               Name yunit = "none", Name zunit = "none", Name xfcn = "none", Name yfcn = "none", Name zfcn = "none", Name xscheme = "linear", Name yscheme = "linear",
               Name zscheme = "linear") {
    return h3_.Set(id, {Bins(nx, xlo, xhi), Bins(ny, ylo, yhi), Bins(nz, zlo, zhi)},
                   {Info(xunit, xfcn, xscheme), Info(yunit, yfcn, yscheme), Info(zunit, zfcn, zscheme)});
  }
  G4bool SetH3(G4int id, const Edges& x, const Edges& y, const Edges& z, Name xunit = "none", Name yunit = "none", Name zunit = "none", Name xfcn = "none", Name yfcn = "none",
               Name zfcn = "none") {
    return h3_.Set(id, {Bins(x), Bins(y), Bins(z)}, {Info(xunit, xfcn, "user"), Info(yunit, yfcn, "user"), Info(zunit, zfcn, "user")});
  }

  // --- profiles: the last pair is a cut on the value, and none when both are 0
  G4int CreateP1(Name name, Name title, G4int n, G4double xlo, G4double xhi, G4double ylo = 0, G4double yhi = 0, Name xunit = "none", Name yunit = "none", Name xfcn = "none",
                 Name yfcn = "none", Name xscheme = "linear") {
    return p1_.Create(name, title, {Bins(n, xlo, xhi), Bins(0, ylo, yhi)}, {Info(xunit, xfcn, xscheme), Info(yunit, yfcn)});
  }
  G4int CreateP1(Name name, Name title, const Edges& x, G4double ylo = 0, G4double yhi = 0, Name xunit = "none", Name yunit = "none", Name xfcn = "none", Name yfcn = "none") {
    return p1_.Create(name, title, {Bins(x), Bins(0, ylo, yhi)}, {Info(xunit, xfcn), Info(yunit, yfcn)});
  }
  G4bool SetP1(G4int id, G4int n, G4double xlo, G4double xhi, G4double ylo = 0, G4double yhi = 0, Name xunit = "none", Name yunit = "none", Name xfcn = "none",
               Name yfcn = "none", Name xscheme = "linear") {
    return p1_.Set(id, {Bins(n, xlo, xhi), Bins(0, ylo, yhi)}, {Info(xunit, xfcn, xscheme), Info(yunit, yfcn)});
  }
  G4bool SetP1(G4int id, const Edges& x, G4double ylo = 0, G4double yhi = 0, Name xunit = "none", Name yunit = "none", Name xfcn = "none", Name yfcn = "none") {
    return p1_.Set(id, {Bins(x), Bins(0, ylo, yhi)}, {Info(xunit, xfcn), Info(yunit, yfcn)});
  }
  G4int CreateP2(Name name, Name title, G4int nx, G4double xlo, G4double xhi, G4int ny, G4double ylo, G4double yhi, G4double zlo = 0, G4double zhi = 0, Name xunit = "none",
                 Name yunit = "none", Name zunit = "none", Name xfcn = "none", Name yfcn = "none", Name zfcn = "none", Name xscheme = "linear", Name yscheme = "linear") {
    return p2_.Create(name, title, {Bins(nx, xlo, xhi), Bins(ny, ylo, yhi), Bins(0, zlo, zhi)}, {Info(xunit, xfcn, xscheme), Info(yunit, yfcn, yscheme), Info(zunit, zfcn)});
  }
  G4int CreateP2(Name name, Name title, const Edges& x, const Edges& y, G4double zlo = 0, G4double zhi = 0, Name xunit = "none", Name yunit = "none", Name zunit = "none",
                 Name xfcn = "none", Name yfcn = "none", Name zfcn = "none") {
    return p2_.Create(name, title, {Bins(x), Bins(y), Bins(0, zlo, zhi)}, {Info(xunit, xfcn), Info(yunit, yfcn), Info(zunit, zfcn)});
  }
  G4bool SetP2(G4int id, G4int nx, G4double xlo, G4double xhi, G4int ny, G4double ylo, G4double yhi, G4double zlo = 0, G4double zhi = 0, Name xunit = "none",
               Name yunit = "none", Name zunit = "none", Name xfcn = "none", Name yfcn = "none", Name zfcn = "none", Name xscheme = "linear", Name yscheme = "linear") {
    return p2_.Set(id, {Bins(nx, xlo, xhi), Bins(ny, ylo, yhi), Bins(0, zlo, zhi)}, {Info(xunit, xfcn, xscheme), Info(yunit, yfcn, yscheme), Info(zunit, zfcn)});
  }
  G4bool SetP2(G4int id, const Edges& x, const Edges& y, G4double zlo = 0, G4double zhi = 0, Name xunit = "none", Name yunit = "none", Name zunit = "none", Name xfcn = "none",
               Name yfcn = "none", Name zfcn = "none") {
    return p2_.Set(id, {Bins(x), Bins(y), Bins(0, zlo, zhi)}, {Info(xunit, xfcn), Info(yunit, yfcn), Info(zunit, zfcn)});
  }

  G4bool FillH1(G4int id, G4double x, G4double weight = 1.0) { return h1_.Fill(id, {{x}}, weight); }
  G4bool FillH2(G4int id, G4double x, G4double y, G4double weight = 1.0) { return h2_.Fill(id, {{x, y}}, weight); }
  G4bool FillH3(G4int id, G4double x, G4double y, G4double z, G4double weight = 1.0) { return h3_.Fill(id, {{x, y, z}}, weight); }
  G4bool FillP1(G4int id, G4double x, G4double y, G4double weight = 1.0) { return p1_.Fill(id, {{x, y}}, weight); }
  G4bool FillP2(G4int id, G4double x, G4double y, G4double z, G4double weight = 1.0) { return p2_.Fill(id, {{x, y, z}}, weight); }

  // --- what all five kinds have, and what they have for each axis
#define G4GPU_OF_KIND(K, m)                                                             \
  G4bool Scale##K(G4int id, G4double factor) { return m.Scale(id, factor); }            \
  G4bool SetFirst##K##Id(G4int id) { return m.SetFirstId(id); }                         \
  G4int GetFirst##K##Id() const { return m.GetFirstId(); }                              \
  G4int GetNof##K##s() const { return m.GetNofHns(); }                                  \
  G4int Get##K##Id(Name name, G4bool warn = true) const { return m.GetId(name, warn); } \
  G4bool List##K(G4bool only_active = true) const { return m.List(only_active); }       \
  void Set##K##Activation(G4bool on) { m.SetActivationToAll(on); }                      \
  void Set##K##Activation(G4int id, G4bool on) { m.SetActivation(id, on); }             \
  void Set##K##Ascii(G4int id, G4bool on) { m.SetAscii(id, on); }                       \
  void Set##K##Plotting(G4int id, G4bool on) { m.SetPlotting(id, on); }                 \
  void Set##K##FileName(G4int id, Name file) { m.SetFileName(id, file); }               \
  G4String Get##K##Name(G4int id) const { return m.GetName(id); }                       \
  G4bool Get##K##Activation(G4int id) const { return m.GetActivation(id); }             \
  G4bool Get##K##Ascii(G4int id) const { return m.GetAscii(id); }                       \
  G4bool Get##K##Plotting(G4int id) const { return m.GetPlotting(id); }                 \
  G4bool Set##K##Title(G4int id, Name title) { return m.SetTitle(id, title); }          \
  G4String Get##K##Title(G4int id) const { return m.GetTitle(id); }
#define G4GPU_LIMITS(K, m, A, d)                                           \
  G4double Get##K##A##min(G4int id) const { return m.GetMinValue(d, id); } \
  G4double Get##K##A##max(G4int id) const { return m.GetMaxValue(d, id); }
#define G4GPU_TITLES(K, m, A, d)                                                             \
  G4bool Set##K##A##AxisTitle(G4int id, Name title) { return m.SetAxisTitle(d, id, title); } \
  G4bool Set##K##A##AxisIsLog(G4int id, G4bool on) { return m.SetAxisIsLog(d, id, on); }     \
  G4String Get##K##A##AxisTitle(G4int id) const { return m.GetAxisTitle(d, id); }            \
  G4bool Get##K##A##AxisIsLog(G4int id) const { return m.GetAxisIsLog(d, id); }
#define G4GPU_UNIT(K, m, name, d) \
  G4double Get##K##name(G4int id) const { return m.GetUnit(d, id); }
#define G4GPU_BINS(K, m, n, width, d)                           \
  G4int Get##K##n(G4int id) const { return m.GetNbins(d, id); } \
  G4double Get##K##width(G4int id) const { return m.GetWidth(d, id); }

  G4GPU_OF_KIND(H1, h1_)
  G4GPU_BINS(H1, h1_, Nbins, Width, 0)
  G4GPU_LIMITS(H1, h1_, X, 0)
  G4GPU_UNIT(H1, h1_, Unit, 0)
  G4GPU_TITLES(H1, h1_, X, 0)
  G4GPU_TITLES(H1, h1_, Y, 1)
  G4String GetH1FileName(G4int id) const { return h1_.GetFileName(id); }

  G4GPU_OF_KIND(H2, h2_)
  G4GPU_BINS(H2, h2_, Nxbins, XWidth, 0)
  G4GPU_BINS(H2, h2_, Nybins, YWidth, 1)
  G4GPU_LIMITS(H2, h2_, X, 0)
  G4GPU_LIMITS(H2, h2_, Y, 1)
  G4GPU_UNIT(H2, h2_, XUnit, 0)
  G4GPU_UNIT(H2, h2_, YUnit, 1)
  G4GPU_TITLES(H2, h2_, X, 0)
  G4GPU_TITLES(H2, h2_, Y, 1)
  G4GPU_TITLES(H2, h2_, Z, 2)

  G4GPU_OF_KIND(H3, h3_)
  G4GPU_BINS(H3, h3_, Nxbins, XWidth, 0)
  G4GPU_BINS(H3, h3_, Nybins, YWidth, 1)
  G4GPU_BINS(H3, h3_, Nzbins, ZWidth, 2)
  G4GPU_LIMITS(H3, h3_, X, 0)
  G4GPU_LIMITS(H3, h3_, Y, 1)
  G4GPU_LIMITS(H3, h3_, Z, 2)
  G4GPU_UNIT(H3, h3_, XUnit, 0)
  G4GPU_UNIT(H3, h3_, YUnit, 1)
  G4GPU_UNIT(H3, h3_, ZUnit, 2)
  G4GPU_TITLES(H3, h3_, X, 0)
  G4GPU_TITLES(H3, h3_, Y, 1)
  G4GPU_TITLES(H3, h3_, Z, 2)

  G4GPU_OF_KIND(P1, p1_)
  G4GPU_BINS(P1, p1_, Nbins, XWidth, 0)
  G4GPU_LIMITS(P1, p1_, X, 0)
  G4GPU_LIMITS(P1, p1_, Y, 1)
  G4GPU_UNIT(P1, p1_, XUnit, 0)
  G4GPU_UNIT(P1, p1_, YUnit, 1)
  G4GPU_TITLES(P1, p1_, X, 0)
  G4GPU_TITLES(P1, p1_, Y, 1)

  G4GPU_OF_KIND(P2, p2_)
  G4GPU_BINS(P2, p2_, Nxbins, XWidth, 0)
  G4GPU_BINS(P2, p2_, Nybins, YWidth, 1)
  G4GPU_LIMITS(P2, p2_, X, 0)
  G4GPU_LIMITS(P2, p2_, Y, 1)
  G4GPU_LIMITS(P2, p2_, Z, 2)
  G4GPU_UNIT(P2, p2_, XUnit, 0)
  G4GPU_UNIT(P2, p2_, YUnit, 1)
  G4GPU_UNIT(P2, p2_, ZUnit, 2)
  G4GPU_TITLES(P2, p2_, X, 0)
  G4GPU_TITLES(P2, p2_, Y, 1)
  G4GPU_TITLES(P2, p2_, Z, 2)
#undef G4GPU_OF_KIND
#undef G4GPU_LIMITS
#undef G4GPU_TITLES
#undef G4GPU_UNIT
#undef G4GPU_BINS
  G4bool SetFirstHistoId(G4int id) {
    G4bool good = SetFirstH1Id(id);
    good &= SetFirstH2Id(id);
    return good & SetFirstH3Id(id);
  }
  G4bool SetFirstProfileId(G4int id) {
    const G4bool good = SetFirstP1Id(id);
    return good & SetFirstP2Id(id);
  }

  // --- ntuples
  G4int CreateNtuple(Name name, Name title) { return ntuples_.Create(name, title); }
#define G4GPU_COLUMN(L, T, Value)                                                                                                      \
  G4int CreateNtuple##L##Column(Name name) { return ntuples_.CreateColumn<T>(ntuples_.CurrentId(), name, nullptr); }                   \
  G4int CreateNtuple##L##Column(Name name, std::vector<T>& vec) { return ntuples_.CreateColumn<T>(ntuples_.CurrentId(), name, &vec); } \
  G4int CreateNtuple##L##Column(G4int ntuple, Name name) { return ntuples_.CreateColumn<T>(ntuple, name, nullptr); }                   \
  G4int CreateNtuple##L##Column(G4int ntuple, Name name, std::vector<T>& vec) { return ntuples_.CreateColumn<T>(ntuple, name, &vec); } \
  G4bool FillNtuple##L##Column(G4int column, Value value) { return ntuples_.Fill<T>(ntuples_.GetFirstId(), column, value); }           \
  G4bool FillNtuple##L##Column(G4int ntuple, G4int column, Value value) { return ntuples_.Fill<T>(ntuple, column, value); }
  G4GPU_COLUMN(I, G4int, G4int)
  G4GPU_COLUMN(F, G4float, G4float)
  G4GPU_COLUMN(D, G4double, G4double)
  G4GPU_COLUMN(S, std::string, Name)
#undef G4GPU_COLUMN
  void FinishNtuple() { ntuples_.Finish(ntuples_.CurrentId()); }
  void FinishNtuple(G4int ntuple) { ntuples_.Finish(ntuple); }
  G4bool AddNtupleRow() { return ntuples_.AddRow(ntuples_.GetFirstId()); }
  G4bool AddNtupleRow(G4int ntuple) { return ntuples_.AddRow(ntuple); }
  /// Merging joins the files of several threads and the others are matters of a root file. There is one thread and no root file here.
  virtual void SetNtupleMerging(G4bool, G4int = 0) { NoMerging("SetNtupleMerging"); }
  virtual void SetNtupleRowWise(G4bool, G4bool = true) { NoMerging("SetNtupleRowWise"); }
  virtual void SetBasketSize(unsigned int) { NoMerging("SetBasketSize"); }
  virtual void SetBasketEntries(unsigned int) { NoMerging("SetBasketEntries"); }
  G4bool SetFirstNtupleId(G4int id) { return ntuples_.SetFirstId(id); }
  G4bool SetFirstNtupleColumnId(G4int id) { return ntuples_.SetFirstColumnId(id); }
  G4int GetFirstNtupleId() const { return ntuples_.GetFirstId(); }
  G4int GetFirstNtupleColumnId() const { return ntuples_.GetFirstColumnId(); }
  G4int GetNofNtuples() const { return ntuples_.GetNofNtuples(); }
  G4bool ListNtuple(G4bool only_active = true) const { return ntuples_.List(only_active); }
  void SetNtupleActivation(G4bool on) { ntuples_.SetActivationToAll(on); }
  void SetNtupleActivation(G4int id, G4bool on) { ntuples_.SetActivation(id, on); }
  void SetNtupleFileName(Name file) { ntuples_.SetFileNameToAll(file); }
  void SetNtupleFileName(G4int id, Name file) { ntuples_.SetFileName(id, file); }
  G4bool GetNtupleActivation(G4int id) const { return ntuples_.GetActivation(id); }
  G4String GetNtupleFileName(G4int id) const { return ntuples_.GetFileName(id); }

  // --- all of them
  /// With activation on, only the objects that are activated are given back, filled and written.
  void SetActivation(G4bool on) { fState.SetIsActivation(on); }
  G4bool GetActivation() const { return fState.GetIsActivation(); }
  G4bool IsActive() const { return GetActivation() && (h1_.IsActive() || h2_.IsActive() || h3_.IsActive() || p1_.IsActive() || p2_.IsActive()); }
  G4bool IsAscii() const { return h1_.IsAscii() || h2_.IsAscii() || h3_.IsAscii() || p1_.IsAscii() || p2_.IsAscii(); }
  G4bool IsPlotting() const { return false; }
  G4bool List(G4bool only_active = true) const {
    G4bool good = ListH1(only_active);
    good &= ListH2(only_active);
    good &= ListH3(only_active);
    good &= ListP1(only_active);
    good &= ListP2(only_active);
    return good & ListNtuple(only_active);
  }
  void SetVerboseLevel(G4int level) { fState.SetVerboseLevel(level); }
  G4int GetVerboseLevel() const { return fState.GetVerboseLevel(); }
  G4String GetType() const { return fState.GetType(); }
  G4String GetFileType() const { return files_.GetFileType(); }

 protected:
  /// @param type "" for the manager that finds the type of the files itself, else the one type it writes
  explicit G4VAnalysisManager(const G4String& type)
      : fState(type), files_(fState, type.empty()), h1_(fState, files_), h2_(fState, files_), h3_(fState, files_), p1_(fState, files_), p2_(fState, files_), ntuples_(fState) {
    AddCommands();
  }
  virtual G4bool OpenFileImpl(const G4String& file) {
    ntuples_.OpenFile(files_.Csv());
    const G4bool good = files_.OpenFile(file);
    ntuples_.MakeAll();
    return good;
  }

  G4AnalysisManagerState fState;
  g4gpu::g4::analysis::Files files_;
  g4gpu::g4::analysis::Hns<1, tools::histo::h1d> h1_;
  g4gpu::g4::analysis::Hns<2, tools::histo::h2d> h2_;
  g4gpu::g4::analysis::Hns<3, tools::histo::h3d> h3_;
  g4gpu::g4::analysis::Hns<2, tools::histo::p1d> p1_;
  g4gpu::g4::analysis::Hns<3, tools::histo::p2d> p2_;
  g4gpu::g4::analysis::Ntuples ntuples_;

 private:
  using Bins = G4HnDimension;
  using Info = G4HnDimensionInformation;
  void NoMerging(const char* function) const {
    G4Analysis::Warn("Ntuple merging is not available with " + GetType() + " output.\nSetting is ignored.", "G4VAnalysisManager", function);
  }
  /// The columns of all histograms that asked for it, in one file with the ending .ascii.
  G4bool WriteAscii() {
    const G4String file = GetFileName(), name = file.substr(0, file.find('.')) + ".ascii";
    fState.Message(G4Analysis::kVL3, "write ASCII", "file", name);
    std::ofstream os(name);
    if (!os) {
      G4Analysis::Warn("Cannot open file. File name is not defined.", "G4VAnalysisManager", "WriteAscii");
      return false;
    }
    os.setf(std::ios::scientific, std::ios::floatfield);
    h1_.WriteAscii(os);
    h2_.WriteAscii(os);
    h3_.WriteAscii(os);
    p1_.WriteAscii(os);
    p2_.WriteAscii(os);
    fState.Message(G4Analysis::kVL1, "write ASCII", "file", name, os.good());
    return os.good();
  }

  void AddCommands() {
    using C = g4gpu::g4::analysis::Commands;
    using Words = C::Words;
    analysis_dir_.SetGuidance("analysis control");
    ntuple_dir_.SetGuidance("ntuple control");
    const auto with_name = [](C& to, const G4String& name, const G4String& guidance, const char* parameter, C::Act act) -> G4UIcmdWithAString& {
      auto& c = to.Add<G4UIcmdWithAString>(name, guidance, std::move(act));
      c.SetParameterName(parameter, false);
      return c;
    };
    const auto with_bool = [](C& to, const G4String& name, const G4String& guidance, const char* parameter, C::Act act) -> G4UIcmdWithABool& {
      auto& c = to.Add<G4UIcmdWithABool>(name, guidance, std::move(act));
      c.SetParameterName(parameter, false);
      return c;
    };
    const auto with_level = [this](const G4String& name, const G4String& guidance, const char* parameter, C::Act act) {
      auto& c = commands_.Add<G4UIcmdWithAnInteger>(name, guidance, std::move(act));
      c.SetParameterName(parameter, false);
      c.SetRange((G4String(parameter) + ">=0 && " + parameter + "<=4").c_str());
    };
    C& all = commands_;
    auto& open = with_name(all, "openFile", "Open analysis file", "FileName", [this](const Words& w) { OpenFile(w[0]); });
    open.SetParameterName("FileName", true);
    open.SetDefaultValue("");
    all.Add<G4UIcmdWithoutParameter>("write", "Write analysis data.", [this](const Words&) { Write(); });
    all.Add<G4UIcmdWithoutParameter>("reset", "Reset analysis data.", [this](const Words&) { Reset(); });
    auto& close = with_bool(all, "closeFile", "Close analysis file and (optionally) reset data.", "IsReset", [this](const Words& w) { CloseFile(C::Bool(w[0])); });
    close.SetParameterName("IsReset", true);
    close.SetDefaultValue(true);
    auto& list = with_bool(all, "list", "List all/activate analysis objects.", "OnlyIfActive", [this](const Words& w) { List(C::Bool(w[0])); });
    list.SetParameterName("OnlyIfActive", true);
    list.SetDefaultValue(true);
    with_bool(all, "setActivation",
              "Set activation. \nWhen this option is enabled, only the histograms marked as activated\nare returned, filled or saved on file.\n"
              "No warning is issued when Get or Fill is called on inactive histogram.",
              "Activation", [this](const Words& w) { SetActivation(C::Bool(w[0])); });
    with_level("verbose", "Set verbose level", "VerboseLevel", [this](const Words& w) { SetVerboseLevel(C::Int(w[0])); });
    with_level("compression", "Set compression level", "CompressionLevel", [this](const Words& w) { SetCompressionLevel(C::Int(w[0])); });
    with_name(all, "setFileName", "Set name for the histograms & ntuple file", "Filename", [this](const Words& w) { SetFileName(w[0]); });
    with_name(all, "setHistoDirName", "Set name for the histograms directory", "HistoDirName", [this](const Words& w) { SetHistoDirectoryName(w[0]); });
    with_name(all, "setNtupleDirName", "Set name for the ntuple directory", "NtupleDirName", [this](const Words& w) { SetNtupleDirectoryName(w[0]); });

    C& n = ntuple_commands_;
    G4UIcommand& on = n.Add("setActivation", "Set activation for the ntuple", [this](const Words& w) { SetNtupleActivation(C::Int(w[0]), C::Bool(w[1])); });
    C::Id(on, "NtupleId", "Ntuple id");
    C::Parameter(on, "NtupleActivation", 'b', true, "Ntuple activation").SetDefaultValue(true);
    with_bool(n, "setActivationToAll", "Set activation to all ntuples", "AllNtupleActivation", [this](const Words& w) { SetActivation(C::Bool(w[0])); });
    G4UIcommand& file = n.Add("setFileName", "Set file name for the ntuple", [this](const Words& w) { SetNtupleFileName(C::Int(w[0]), w[1]); });
    C::Id(file, "NtupleId", "Ntuple id");
    C::Parameter(file, "NtupleFileName", 's', false, "Ntuple file name");
    with_name(n, "setFileNameToAll", "Set file name to all ntuples", "AllNtupleFileName", [this](const Words& w) { SetFileName(w[0]); });
    G4UIcommand& ntuples = n.Add("list", "List all/active ntuples", [this](const Words& w) { ListNtuple(C::Bool(w[0])); });
    ntuples.AvailableForStates(G4State_Idle, G4State_GeomClosed, G4State_EventProc);
    C::Parameter(ntuples, "onlyIfActive", 'b', true, "Option whether to list only active objects").SetDefaultValue("true");
  }

  G4UIdirectory analysis_dir_{"/analysis/"}, ntuple_dir_{"/analysis/ntuple/"};
  g4gpu::g4::analysis::Commands commands_{"/analysis/", "G4AnalysisMessenger"}, ntuple_commands_{"/analysis/ntuple/", "G4NtupleMessenger"};
};
