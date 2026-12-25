// G4AnalysisManager: the type of its files comes from the ending of the file's name or from SetDefaultFileType(). See G4VAnalysisManager.hh.
#pragma once
#include "g4/G4ToolsAnalysisManager.hh"

class G4GenericAnalysisManager : public G4ToolsAnalysisManager {
 public:
  ~G4GenericAnalysisManager() override { One<G4GenericAnalysisManager>::p = nullptr; }
  static G4GenericAnalysisManager* Instance() { return One<G4GenericAnalysisManager>::Get(); }
  static G4bool IsInstance() { return One<G4GenericAnalysisManager>::p != nullptr; }

  void SetDefaultFileType(const G4String& type) { files_.SetDefaultFileType(type); }
  G4String GetDefaultFileType() const { return files_.GetDefaultFileType(); }

  /// One object into a file of its own, at once.
  G4bool WriteH1(G4int id, const G4String& file) { return h1_.WriteOne(id, file); }
  G4bool WriteH2(G4int id, const G4String& file) { return h2_.WriteOne(id, file); }
  G4bool WriteH3(G4int id, const G4String& file) { return h3_.WriteOne(id, file); }
  G4bool WriteP1(G4int id, const G4String& file) { return p1_.WriteOne(id, file); }
  G4bool WriteP2(G4int id, const G4String& file) { return p2_.WriteOne(id, file); }

  /// Kept until the first file is opened: only then it is known whether its type can merge.
  void SetNtupleMerging(G4bool merge, G4int = 0) override { merge_ = merge; }
  void SetNtupleRowWise(G4bool, G4bool = true) override {}
  void SetBasketSize(unsigned int) override {}
  void SetBasketEntries(unsigned int) override {}

 protected:
  G4bool OpenFileImpl(const G4String& file) override {
    using namespace G4Analysis;
    fState.Message(kVL4, "open", "file", file);
    G4String full = file;
    if (GetExtension(file).empty()) {
      const G4String type = files_.GetDefaultFileType();
      if (type.empty()) {
        G4Exception("G4GenericAnalysisManager::OpenFileImpl", "Analysis_F001", FatalException,
                    ("Cannot open file \"" + file +
                     "\".\nPlease, use a file name with an extension or define the default file type\nvia G4AnalysisManager::SetDefaultFileType()")
                        .c_str());
      }
      full = file + "." + type;
    }
    if (!has_ntuple_files_) { MakeNtupleFiles(GetExtension(full)); }
    const G4bool good = has_ntuple_files_ ? G4ToolsAnalysisManager::OpenFileImpl(full) : files_.OpenFile(full);
    fState.Message(kVL3, "open", "file", file, good);
    return good;
  }

 private:
  friend struct One<G4GenericAnalysisManager>;
  G4GenericAnalysisManager() : G4ToolsAnalysisManager("") {
    auto& type = type_command_.Add<G4UIcmdWithAString>("setDefaultFileType", "Set default output file type",
                                                       [this](const g4gpu::g4::analysis::Commands::Words& w) { SetDefaultFileType(w[0]); });
    type.SetParameterName("DefaultFileType", false);
    type.SetCandidates("csv root xml");
  }
  void MakeNtupleFiles(const G4String& type) {
    using namespace G4Analysis;
    if (GetOutput(type) == G4AnalysisOutput::kNone) { return Warn("The file type " + type + "is not supported.", "G4GenericAnalysisManager", "CreateNtupleFileManager"); }
    ntuples_.SetFileType(type);
    fState.Message(kVL4, "create", "ntuple file manager", type);
    files_.Make(type);
    has_ntuple_files_ = true;
    if (merge_) { Warn("Ntuple merging is not available with " + type + " output.\nSetting is ignored.", "G4GenericAnalysisManager", "CreateNtupleFileManager"); }
    fState.Message(kVL3, "create", "ntuple file manager", type);
  }

  G4bool merge_ = false, has_ntuple_files_ = false;
  g4gpu::g4::analysis::Commands type_command_{"/analysis/", "G4GenericAnalysisMessenger"};
};
