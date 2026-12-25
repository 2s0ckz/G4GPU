// The files and the commands of the analysis manager (G4VAnalysisManager.hh, docs/RISK.md V1204).
#pragma once
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <utility>
#include "g4/G4AnalysisUtilities.hh"
#include "g4/G4UIcmdWithoutParameter.hh"

namespace g4gpu::g4::analysis {

using G4Analysis::kVL1;
using G4Analysis::kVL2;
using G4Analysis::kVL3;
using G4Analysis::kVL4;
using G4Analysis::Warn;

[[noreturn]] inline void RefuseType(const G4String& type) {
  Refuse(("an analysis file of type " + type).c_str(),
         "Only csv files are written here. The line /analysis/setDefaultFileType csv in the macro is enough, unless the program itself names the file with another ending, as in OpenFile(\"run.root\"): that ending wins over the line, so take it off there or write .csv.");
}

/// The csv files under their names. A file that got no histogram and no row is deleted when the files are closed.
class CsvFiles {
 public:
  using File = std::shared_ptr<std::ofstream>;
  explicit CsvFiles(const G4AnalysisManagerState& s) : s_(s) {}

  const G4String& GetFileName() const { return name_; }
  G4bool SetFileName(const G4String& file) {
    name_ = file;
    const G4String type = G4Analysis::GetExtension(file);
    if (!type.empty() && type != "csv") {
      name_ = G4Analysis::GetBaseName(file) + ".csv";
      Warn(file + " file extension is not valid for csv output.\n" + name_ + " will be used.", "G4VFileManager", "SetFileName");
    }
    return true;
  }
  G4bool OpenFile(const G4String& file) {
    name_ = file;
    open_ = true;
    return true;
  }
  G4bool IsOpen() const { return open_; }

  G4bool SetHistoDirectory(const G4String& d) { return SetDirectory(histo_dir_, d, "Histo", "Histograms"); }
  G4bool SetNtupleDirectory(const G4String& d) { return SetDirectory(ntuple_dir_, d, "Ntuple", "Ntuples"); }

  /// In the current directory, unless one was set.
  G4String HnFileName(const G4String& type, const G4String& name) const { return In(histo_dir_, G4Analysis::GetNameWith(name_, "csv", "_" + type + "_" + name)); }
  G4String NtupleFileName(const G4String& own_file, const G4String& ntuple) const {
    return In(ntuple_dir_, own_file.empty() ? G4Analysis::GetNameWith(name_, "csv", "_nt_" + ntuple, s_.GetCycle()) : WithCycle(own_file));
  }
  G4String WithCycle(const G4String& file) const { return G4Analysis::GetNameWith(file, "csv", "", s_.GetCycle()); }

  File Get(const G4String& file) const {
    const auto it = files_.find(file);
    return it == files_.end() ? nullptr : it->second.file;
  }
  File Create(const G4String& file) {
    if (const File there = Get(file)) {
      if (s_.GetCycle() != 0) { return there; }
      Warn("File " + file + " already exists.", kClass, "CreateTFile");
      return nullptr;
    }
    if (files_.count(file) == 0) { s_.Message(kVL4, "create", "fileInformation", file); }
    Info& f = files_[file];
    s_.Message(kVL4, "create", "file", file);
    const File made = std::make_shared<std::ofstream>(file);
    if (made->fail()) {
      Warn("Cannot create file " + file, "G4CsvFileManager", "CreateFileImpl");
      Warn("Failed to create file " + file, kClass, "CreateTFile");
      return nullptr;
    }
    f = Info{made, true, true, false};
    s_.Message(kVL1, "create", "file", file);
    return made;
  }
  G4bool OpenFiles() {
    G4bool good = true;
    for (auto& f : files_) {
      if (!f.second.file) { good &= Create(f.first) != nullptr; }
    }
    return good;
  }
  G4bool SetIsEmpty(const G4String& file, G4bool empty) {
    const auto it = files_.find(file);
    if (it == files_.end()) {
      Warn("Failed to get file " + file, kClass, "SetIsEmpty");
      return false;
    }
    s_.Message(kVL4, "notify not empty", "file", file);
    if (it->second.empty) {
      it->second.empty = empty;
      if (!empty) { s_.Message(kVL3, "notify not empty", "file", file); }
    }
    return true;
  }
  G4bool WriteFiles() {
    for (auto& f : files_) {
      if (!f.second.open) { continue; }
      s_.Message(kVL4, "write", "file", f.first);
      s_.Message(kVL1, "write", "file", f.first);
    }
    return true;
  }
  G4bool CloseFiles() {
    for (auto& f : files_) {
      if (!f.second.open) { continue; }
      s_.Message(kVL4, "close", "file", f.first);
      f.second.file->close();
      s_.Message(kVL1, "close", "file", f.first);
      f.second.file.reset();
      f.second.open = false;
    }
    open_ = false;
    return true;
  }
  G4bool DeleteEmptyFiles() {
    G4bool good = true;
    for (auto& f : files_) {
      if (!f.second.empty || f.second.deleted) { continue; }
      s_.Message(kVL4, "delete", "empty file", f.first);
      const G4bool gone = std::remove(f.first.c_str()) == 0;
      s_.Message(kVL1, "delete", "empty file", f.first, gone);
      good &= gone;
      f.second.deleted = true;
    }
    return good;
  }
  void Clear() {
    files_.clear();
    s_.Message(kVL2, "clear", "files");
  }

 private:
  static constexpr const char* kClass = "G4TFileManager<FT>";
  struct Info {
    File file;
    G4bool open = false, empty = true, deleted = false;
  };
  static G4String In(const G4String& dir, const G4String& file) { return dir.empty() ? file : "./" + dir + "/" + file; }
  G4bool SetDirectory(G4String& dir, const G4String& name, const G4String& which, const G4String& objects) {
    std::error_code none;
    if (std::filesystem::is_directory(std::string(name), none)) {
      dir = name;
      return true;
    }
    Warn("Directory " + name + " does not exists.\n" + objects + " will be written in the current directory.", "G4CsvFileManager", "Set" + which + "DirectoryName");
    return false;
  }

  const G4AnalysisManagerState& s_;
  G4String name_, histo_dir_, ntuple_dir_;
  G4bool open_ = false;
  std::map<G4String, Info> files_;
};

/// What stands between the manager and its files. G4AnalysisManager finds the type in the file's name or in the default type and makes the files when they are first needed;
/// G4CsvAnalysisManager has them from the start.
class Files {
 public:
  Files(const G4AnalysisManagerState& s, G4bool generic) : s_(s), generic_(generic) {
    if (!generic) { csv_ = std::make_unique<CsvFiles>(s_); }
  }
  G4String GetFileType() const { return generic_ ? "" : "csv"; }
  const G4String& GetFileName() const { return generic_ ? name_ : csv_->GetFileName(); }
  const G4String& GetHistoDirectoryName() const { return histo_dir_; }
  const G4String& GetNtupleDirectoryName() const { return ntuple_dir_; }
  const G4String& GetDefaultFileType() const { return default_type_; }
  void SetDefaultFileType(const G4String& type) {
    if (G4Analysis::GetOutput(type) == G4AnalysisOutput::kNone) {
      return Warn("The file type " + type + "is not supported.\nThe default type " + default_type_ + " will be used.", kClass, "SetDeafultFileType");
    }
    default_type_ = type;
  }
  G4bool SetFileName(const G4String& file) {
    if (!generic_) { return csv_->SetFileName(file); }
    name_ = file;
    return true;
  }
  /// For a histogram's own file. One of another type is refused at once: its histogram would be lost only at the end of the run.
  void AddFileName(const G4String& file) {
    const G4AnalysisOutput type = G4Analysis::GetOutput(G4Analysis::GetExtension(file, "csv"), false);
    if (generic_ && type != G4AnalysisOutput::kCsv && type != G4AnalysisOutput::kNone) { RefuseType(G4Analysis::GetOutputName(type)); }
    for (const G4String& f : own_files_) {
      if (f == file) { return; }
    }
    own_files_.push_back(file);
  }
  G4bool SetHistoDirectoryName(const G4String& d) { return SetDirectory(histo_dir_, d, "Histo", &CsvFiles::SetHistoDirectory); }
  G4bool SetNtupleDirectoryName(const G4String& d) { return SetDirectory(ntuple_dir_, d, "Ntuple", &CsvFiles::SetNtupleDirectory); }

  /// @return the files that @p file belongs to, or null for a type that does not exist
  CsvFiles* For(const G4String& file) {
    const G4String type = G4Analysis::GetExtension(file, generic_ ? default_type_ : "");
    if (!generic_) {
      if (!type.empty() && type != "csv") {
        Warn("The file extension differs from csv output type.\ncsv output type will be used.", "G4VAnalysisManager", "GetFileManager");
      }
      return csv_.get();
    }
    if (G4Analysis::GetOutput(type) == G4AnalysisOutput::kNone) {
      Warn("The file extension " + type + "is not supported.", kClass, "GetFileManager");
      return nullptr;
    }
    return Make(type);
  }
  /// The files of a type that exists.
  CsvFiles* Make(const G4String& type) {
    if (type != "csv") { RefuseType(type); }
    if (!csv_) {
      s_.Message(kVL4, "create", "file manager", type);
      csv_ = std::make_unique<CsvFiles>(s_);
      if (!histo_dir_.empty()) { csv_->SetHistoDirectory(histo_dir_); }
      if (!ntuple_dir_.empty()) { csv_->SetNtupleDirectory(ntuple_dir_); }
      s_.Message(kVL3, "create", "file manager", type);
    }
    return csv_.get();
  }
  CsvFiles* Csv() { return csv_.get(); }

  G4bool OpenFile(const G4String& file) {
    if (!generic_) { return csv_->OpenFile(file); }
    CsvFiles* const files = For(file);
    if (files == nullptr) { return false; }
    default_type_ = "csv";
    s_.Message(kVL4, "open", "analysis file", file);
    name_ = file;
    files->SetFileName(file);
    files->OpenFile(file);
    locked_ = open_ = true;
    s_.Message(kVL1, "open", "analysis file", file);
    return true;
  }
  G4bool IsOpenFile() const { return generic_ ? open_ : csv_->IsOpen(); }

  /// The histograms' own files, of which each cycle has another.
  void OpenFiles() {
    if (!generic_) {
      csv_->OpenFiles();
      return;
    }
    s_.Message(kVL4, "open", "analysis files");
    G4bool good = true;
    for (const G4String& f : own_files_) {
      CsvFiles* const files = For(f);
      if (files == nullptr) {
        Warn("Cannot get file manager for " + f, kClass, "OpenFiles");
        continue;
      }
      good &= files->Create(files->WithCycle(f)) != nullptr;
    }
    s_.Message(kVL3, "open", "analysis files", "", good);
  }
  G4bool WriteFiles() { return All("write", "files", "analysis files", &CsvFiles::WriteFiles); }
  G4bool CloseFiles() {
    const G4bool good = All("close", "files", "analysis files", &CsvFiles::CloseFiles);
    open_ = false;
    return good;
  }
  G4bool DeleteEmptyFiles() { return All("delete", "empty files", "empty files", &CsvFiles::DeleteEmptyFiles); }
  void Clear() {
    if (csv_) { csv_->Clear(); }
    locked_ = false;
  }

 private:
  static constexpr const char* kClass = "G4GenericFileManager";
  /// Once a file was opened a directory is not to change. (11.1.1 says so, gives false back and changes it all the same.)
  G4bool SetDirectory(G4String& dir, const G4String& name, const G4String& which, G4bool (CsvFiles::*set)(const G4String&)) {
    if (!generic_) {
      const G4bool good = (csv_.get()->*set)(name);
      if (good) { dir = name; }
      return good;
    }
    G4bool good = !locked_;
    if (good) {
      dir = name;
    } else {
      Warn("Cannot set " + which + " directory name as its value was already used.", "G4VFileManager", "Set" + which + "DirectoryName");
    }
    if (csv_) { good &= (csv_.get()->*set)(name); }
    return good;
  }
  G4bool All(const char* action, const char* objects, const char* all, G4bool (CsvFiles::*act)()) {
    if (!generic_) { return (csv_.get()->*act)(); }
    s_.Message(kVL4, action, all);
    if (csv_) { s_.Message(kVL4, action, "csv", objects); }
    const G4bool good = !csv_ || (csv_.get()->*act)();
    s_.Message(kVL3, action, all, "", good);
    return good;
  }

  const G4AnalysisManagerState& s_;
  const G4bool generic_;
  G4String name_, default_type_, histo_dir_, ntuple_dir_;
  std::vector<G4String> own_files_;
  G4bool locked_ = false, open_ = false;
  std::unique_ptr<CsvFiles> csv_;
};

/// Commands with what each does. A line whose words are fewer than the parameters (an empty title in quotes) is not carried out, as in 11.1.1.
class Commands : public G4UImessenger {
 public:
  using Words = std::vector<G4String>;
  using Act = std::function<void(const Words&)>;
  /// @param in_class the class that a warning names
  Commands(const G4String& directory, const char* in_class) : directory_(directory), class_(in_class) {}

  template <typename C = G4UIcommand>
  C& Add(const G4String& name, const G4String& guidance, Act act) {
    auto c = std::make_unique<C>(directory_ + name, this);
    C& ref = *c;
    ref.SetGuidance(guidance);
    ref.AvailableForStates(G4State_PreInit, G4State_Idle);
    commands_.emplace_back(std::move(c), std::move(act));
    return ref;
  }
  static G4UIparameter& Parameter(G4UIcommand& c, const G4String& name, char type, G4bool omittable, const G4String& guidance) {
    auto* const p = new G4UIparameter(name.c_str(), type, omittable);
    p->SetGuidance(guidance);
    c.SetParameter(p);
    return *p;
  }
  static void Id(G4UIcommand& c, const G4String& name, const G4String& guidance) { Parameter(c, name, 'i', false, guidance).SetParameterRange(name + ">=0"); }

  void SetNewValue(G4UIcommand* command, G4String value) override {
    for (auto& c : commands_) {
      if (c.first.get() != command) { continue; }
      Words words;
      if (command->GetCommandType() == G4UIcommand::WithAStringCmd) {
        words.push_back(value);
      } else {
        G4Analysis::Tokenize(value, words);
        if (words.size() != command->GetParameterEntries()) {
          return Warn("Got wrong number of \"" + command->GetCommandName() + "\" parameters: " + std::to_string(words.size()) + " instead of " +
                          std::to_string(command->GetParameterEntries()) + " expected",
                      class_, "WarnAboutParameters");
        }
      }
      return c.second(words);
    }
  }
  static G4bool Bool(const G4String& s) { return G4UIcommand::ConvertToBool(s); }
  static G4int Int(const G4String& s) { return G4UIcommand::ConvertToInt(s); }

 private:
  G4String directory_;
  const char* class_;
  std::vector<std::pair<std::unique_ptr<G4UIcommand>, Act>> commands_;
};

}  // namespace g4gpu::g4::analysis
