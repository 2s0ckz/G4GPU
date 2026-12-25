// The ntuples of the analysis manager (G4VAnalysisManager.hh, docs/RISK.md V1204).
#pragma once
#include <algorithm>
#include <iomanip>
#include <type_traits>
#include "g4/G4AnalysisFiles.hh"

namespace g4gpu::g4::analysis {

/// A column: I int, F float, D double, S string. With a vector of the program's it writes that one's values and is not filled.
struct Column {
  G4String name;
  char kind;
  const void* vec;
};
template <typename T>
constexpr char ColumnKind() {
  return std::is_same<T, G4int>::value ? 'I' : std::is_same<T, G4float>::value ? 'F' : std::is_same<T, G4double>::value ? 'D' : 'S';
}

/// An ntuple as the program describes it, before a file is open.
struct NtupleBooking {
  G4int id;
  G4String name, title;
  std::vector<Column> columns;
  G4String file;
  G4bool activation = true;
};

/// An ntuple in its file.
class CsvNtuple {
 public:
  CsvNtuple(CsvFiles::File file, const NtupleBooking& b) : file_(std::move(file)), os_(*file_), title_(b.title) {
    for (const Column& c : b.columns) {
      for (const Cell& there : cells_) {
        if (there.c.name != c.name) { continue; }
        G4cerr << "tools::wcsv_ntuple::wcsv_ntuple : create_column(" << c.name << ") failed." << std::endl;
        cells_.clear();
        return;
      }
      cells_.push_back(Cell{c, 0, 0, 0, {}});
    }
  }
  std::size_t Columns() const { return cells_.size(); }
  void WriteHeader() {
    os_ << "#class tools::wcsv::ntuple" << std::endl << "#title " << title_ << std::endl << "#separator 44" << std::endl << "#vector_separator 59" << std::endl;
    for (const Cell& c : cells_) {
      os_ << "#column " << (c.c.kind == 'I' ? "int" : c.c.kind == 'F' ? "float" : c.c.kind == 'D' ? "double" : "string") << (c.c.vec != nullptr ? "[]" : "") << " " << c.c.name
          << std::endl;
    }
  }
  void WriteHippoHeader() {
    os_ << title_ << std::endl;
    for (std::size_t n = 0; n < cells_.size(); ++n) { os_ << (n == 0 ? "" : "\t") << cells_[n].c.name; }
    os_ << std::endl;
  }
  template <typename T>
  G4bool Fill(std::size_t n, const T& v) {
    Cell& c = cells_[n];
    if (c.c.vec != nullptr || c.c.kind != ColumnKind<T>()) { return false; }
    if constexpr (std::is_same<T, G4int>::value) { c.i = v; }
    if constexpr (std::is_same<T, G4float>::value) { c.f = v; }
    if constexpr (std::is_same<T, G4double>::value) { c.d = v; }
    if constexpr (std::is_same<T, std::string>::value) { c.s = v; }
    return true;
  }
  /// Writes the row; a column that is not filled for the next one has 0 there.
  G4bool AddRow() {
    if (cells_.empty()) { return false; }
    for (std::size_t n = 0; n < cells_.size(); ++n) {
      if (n > 0) { os_ << ','; }
      Cell& c = cells_[n];
      switch (c.c.kind) {
        case 'I': Put(c, c.i); break;
        case 'F': Put(c, c.f); break;
        case 'D': Put(c, c.d); break;
        default: Put(c, c.s); break;
      }
    }
    os_ << std::endl;
    return true;
  }

 private:
  struct Cell {
    Column c;
    G4int i;
    G4float f;
    G4double d;
    std::string s;
  };
  template <typename T>
  void Put(Cell& c, T& v) {
    if (c.c.vec == nullptr) {
      os_ << v;
      v = T();
      return;
    }
    const char* between = "";
    for (const T& x : *static_cast<const std::vector<T>*>(c.c.vec)) {
      os_ << between << x;
      between = ";";
    }
  }
  CsvFiles::File file_;  // kept, for the files let it go when they are closed
  std::ofstream& os_;
  std::string title_;
  std::vector<Cell> cells_;
};

/// The bookings, which outlive every file, and the ntuples of the file that is open.
class Ntuples {
 public:
  explicit Ntuples(const G4AnalysisManagerState& s) : s_(s) {}

  // --- booking
  G4int Create(const G4String& name, const G4String& title) {
    if (!Named(name, "Ntuple")) { return G4Analysis::kInvalidId; }
    s_.Message(kVL4, "create", "ntuple booking", name);
    const G4int id = static_cast<G4int>(bookings_.size()) + first_id_;
    bookings_.push_back(NtupleBooking{id, name, title, {}, "", true});
    locked_ = true;
    s_.Message(kVL2, "create", "ntuple booking", name + " ntupleId " + std::to_string(id));
    return id;
  }
  G4int CurrentId() const { return static_cast<G4int>(bookings_.size()) + first_id_ - 1; }
  template <typename T>
  G4int CreateColumn(G4int id, const G4String& name, const std::vector<T>* vec) {
    if (!Named(name, "NtupleColumn")) { return G4Analysis::kInvalidId; }
    s_.Message(kVL4, "create", "ntuple T column", " ntupleId " + std::to_string(id));
    NtupleBooking* const b = Booking(id, "CreateNtupleTColumn");
    if (b == nullptr) { return G4Analysis::kInvalidId; }
    b->columns.push_back(Column{name, ColumnKind<T>(), vec});
    columns_locked_ = true;
    s_.Message(kVL2, "create", "ntuple T column", name + " ntupleId " + std::to_string(id));
    return static_cast<G4int>(b->columns.size()) - 1 + first_column_;
  }
  /// With a file open the ntuple is made at once. (11.1.1 crashes there on a number that has no ntuple.)
  void Finish(G4int id) {
    const NtupleBooking* const b = Booking(id, "FinishNtuple");
    if (b != nullptr && files_ != nullptr) { Make(*b); }
  }
  G4bool SetFirstId(G4int id) {
    if (locked_) {
      Warn("Cannot set FirstId as its value was already used.", "G4BaseAnalysisManager", "SetFirstId");
      return false;
    }
    first_id_ = id;
    return true;
  }
  G4bool SetFirstColumnId(G4int id) {
    if (columns_locked_) {
      Warn("Cannot set FirstNtupleColumnId as its value was already used.", kBookings, "SetFirstNtupleColumnId");
      return false;
    }
    first_column_ = id;
    return true;
  }
  G4int GetFirstId() const { return first_id_; }
  G4int GetFirstColumnId() const { return first_column_; }
  void SetActivationToAll(G4bool on) {
    for (NtupleBooking& b : bookings_) { b.activation = on; }
    for (auto& o : open_) {
      if (o) { o->activation = on; }
    }
  }
  void SetActivation(G4int id, G4bool on) {
    if (NtupleBooking* const b = Booking(id, "SetActivation")) { b->activation = on; }
    if (files_ == nullptr) { return; }
    if (Open* const o = Find(id, "SetActivation")) { o->activation = on; }
  }
  G4bool GetActivation(G4int id) const {
    if (files_ != nullptr) {
      const Open* const o = Find(id, "GetActivation");
      return o != nullptr && o->activation;
    }
    const NtupleBooking* const b = Booking(id, "GetActivation");
    return b != nullptr && b->activation;
  }
  void SetFileNameToAll(const G4String& file) {
    for (NtupleBooking& b : bookings_) { b.file = file; }
  }
  void SetFileName(G4int id, const G4String& file) {
    NtupleBooking* const b = Booking(id, "SetFileName");
    if (b == nullptr || b->file == file) { return; }
    const G4String type = G4Analysis::GetExtension(file);
    if (!type.empty() && G4Analysis::GetOutput(type) == G4AnalysisOutput::kNone) {
      return Warn("The file extension " + type + " is not supported.", kBookings, "SetFileName");
    }
    b->file = type.empty() && !type_.empty() ? file + "." + type_ : file;
  }
  G4String GetFileName(G4int id) const {
    const NtupleBooking* const b = Booking(id, "GetFileName");
    return b == nullptr ? G4String() : b->file;
  }
  /// The type of the first file that is opened; an ntuple with another one in its file's name changes over to it.
  void SetFileType(const G4String& type) {
    if (type_ == type) { return; }
    type_ = type;
    for (NtupleBooking& b : bookings_) {
      const G4String own = G4Analysis::GetExtension(b.file);
      if (b.file.empty() || own == type) { continue; }
      if (!own.empty()) { Warn("Writing ntuples in files of different output types " + type + ", " + own + " is not supported.", kBookings, "SetFileType"); }
      b.file = G4Analysis::GetBaseName(b.file) + "." + type;
    }
  }

  // --- the open file
  G4bool IsOpen() const { return files_ != nullptr; }
  /// The ntuples of the file before are gone; those of this one come with MakeAll(), when the file has its name.
  void OpenFile(CsvFiles* files) {
    open_.clear();
    made_ = 0;
    new_cycle_ = hippo_ = false;
    commented_ = true;
    files_ = files;
  }
  void MakeAll() {
    for (const NtupleBooking& b : bookings_) { Make(b); }
  }
  void SetIsCommentedHeader(G4bool on) { commented_ = on; }
  void SetIsHippoHeader(G4bool on) { hippo_ = on; }
  G4int GetNofNtuples() const { return made_; }

  template <typename T>
  G4bool Fill(G4int id, G4int column, const T& value) {
    NeedFile();
    if (new_cycle_ && made_ == 0) {
      MakeAll();
      new_cycle_ = false;
    }
    if (s_.GetIsActivation() && !GetActivation(id)) { return false; }
    const Open* const o = Find(id, "FillNtupleTColumn");
    if (o == nullptr) { return false; }
    if (!o->ntuple) {
      Warn("Ntuple " + std::to_string(id) + " does not exist.", kNtuples, "FillNtupleTColumn");
      return false;
    }
    const G4int n = column - first_column_;
    if (n < 0 || n >= static_cast<G4int>(o->ntuple->Columns())) {
      Warn("Ntuple " + std::to_string(id) + " column " + std::to_string(column) + " does not exist.", kNtuples, "FillNtupleTColumn");
      return false;
    }
    if (!o->ntuple->Fill(n, value)) {
      Warn("Column type does not match:  ntuple " + std::to_string(id) + " column " + std::to_string(column) + " value " + G4Analysis::ToString(value), kNtuples,
           "FillNtupleTColumn");
      return false;
    }
    if (s_.IsVerbose(kVL4)) {
      s_.Message(kVL4, "fill", "ntuple T column", " ntupleId " + std::to_string(id) + " column " + std::to_string(column) + " value " + G4Analysis::ToString(value));
    }
    return true;
  }
  G4bool AddRow(G4int id) {
    NeedFile();
    if (s_.GetIsActivation() && !GetActivation(id)) { return false; }
    const auto say = [&] {
      if (s_.IsVerbose(kVL4)) { s_.Message(kVL4, "add", "ntuple row", " ntupleId " + std::to_string(id)); }
    };
    say();
    Open* const o = Find(id, "AddNtupleRow");
    if (o == nullptr || !o->ntuple) { return false; }
    if (!o->ntuple->AddRow()) { Warn("Ntuple " + std::to_string(id) + " adding row has failed.", kNtuples, "AddTNtupleRow"); }
    o->has_fill = true;
    say();
    return true;
  }

  /// Tells the files which of them have rows.
  G4bool Write() {
    G4bool good = true;
    for (auto& o : open_) {
      if (o && o->ntuple) { good &= files_->SetIsEmpty(files_->NtupleFileName(o->file_name, o->booking.name), !o->has_fill); }
    }
    return good;
  }
  /// Ends the ntuples. After Reset() a Fill makes them again, after CloseFile() it does not.
  void Reset() {
    for (auto& o : open_) {
      if (o) { o->ntuple.reset(); }
    }
    made_ = 0;
  }
  void SetNewCycle(G4bool on) { new_cycle_ = on; }
  void Clear() {
    bookings_.clear();
    columns_locked_ = false;
    s_.Message(kVL2, "clear", "ntupleBookings");
    if (files_ == nullptr) { return; }
    open_.clear();
    made_ = 0;
    s_.Message(kVL2, "clear", "ntuples");
  }
  G4bool List(G4bool only_active) const {
    if (files_ == nullptr) { return false; }
    const std::ios_base::fmtflags flags(G4cout.flags());
    std::size_t names = 0, titles = 0, active = 0;
    for (const auto& o : open_) {
      names = (std::max)(names, o->booking.name.size());
      titles = (std::max)(titles, o->booking.title.size());
      active += o->activation;
    }
    G4cout << "Ntuple: " << active << " active ";
    if (!only_active) { G4cout << " of " << made_ << " defined "; }
    G4cout << G4endl;
    const int width = static_cast<int>(std::to_string(made_ + first_id_).size());
    for (std::size_t n = 0; n < open_.size(); ++n) {
      const Open& o = *open_[n];
      if (s_.GetIsActivation() && only_active && !o.activation) { continue; }
      G4cout << "   id: " << std::setw(width) << first_id_ + n << " name: \"" << std::setw(static_cast<int>(names) + 2) << std::left << o.booking.name + "\"" << " title: \""
             << std::setw(static_cast<int>(titles) + 2) << std::left << o.booking.title + "\"";
      if (!only_active) { G4cout << " active: " << std::boolalpha << o.activation; }
      G4cout << G4endl;
    }
    G4cout.flags(flags);
    return G4cout.good();
  }

 private:
  static constexpr const char* kBookings = "G4NtupleBookingManager";
  static constexpr const char* kNtuples = "G4TNtupleManager<NT,FT>";
  struct Open {
    explicit Open(const NtupleBooking& b) : booking(b), file_name(b.file), activation(b.activation) {}
    NtupleBooking booking;
    G4String file_name;
    G4bool activation, has_fill = false;
    std::unique_ptr<CsvNtuple> ntuple;
  };

  static G4bool Named(const G4String& name, const G4String& what) {
    if (!name.empty()) { return true; }
    Warn("Empty " + what + " name is not allowed.\n" + what + " was not created.", kBookings, "CheckName");
    return false;
  }
  /// (11.1.1 crashes here.)
  void NeedFile() const {
    if (files_ != nullptr) { return; }
    G4Exception("G4VAnalysisManager::FillNtuple", "Analysis_F002", FatalException, "An ntuple is filled before a file was opened: call OpenFile() first.");
    std::abort();  // a handler of the program's own may have let it pass, and there is nothing to fill
  }
  NtupleBooking* Booking(G4int id, const char* function) const {
    const G4int n = id - first_id_;
    if (n >= 0 && n < static_cast<G4int>(bookings_.size())) { return &bookings_[n]; }
    Warn("Ntuple booking " + std::to_string(id) + " does not exist.", kBookings, function);
    return nullptr;
  }
  Open* Find(G4int id, const char* function) const {
    const G4int n = id - first_id_;
    if (n >= 0 && n < static_cast<G4int>(open_.size()) && open_[n]) { return open_[n].get(); }
    Warn("Ntuple " + std::to_string(id) + " does not exist.", kNtuples, function);
    return nullptr;
  }

  void Make(const NtupleBooking& b) {
    s_.Message(kVL4, "create from booking", "ntuple", b.name);
    const std::size_t n = b.id - first_id_;
    while (n >= open_.size()) { open_.push_back(nullptr); }
    if (!open_[n]) { open_[n] = std::make_unique<Open>(b); }
    Open& o = *open_[n];
    if (s_.GetIsActivation() && !o.activation) { return; }
    if (o.ntuple) { return Warn("Ntuple " + std::to_string(b.id) + " already exists.", kNtuples, "CreateNtuple"); }
    MakeFile(o);
    if (!files_->GetFileName().empty()) {
      if (!o.ntuple) { MakeFile(o); }  // twice, as in 11.1.1: a file that cannot be made gives its warnings twice
      if (!o.ntuple) {
        Warn("Creating ntuple has failed.", "G4CsvNtupleManager", "FinishTNtuple");
      } else if (commented_) {
        o.ntuple->WriteHeader();
      } else if (hippo_) {
        o.ntuple->WriteHippoHeader();
      }
    }
    s_.Message(kVL3, "create from booking", "ntuple", b.name);
  }
  void MakeFile(Open& o) {
    G4String file = files_->NtupleFileName(o.file_name, o.booking.name);
    while (files_->Get(file)) {
      const G4String other = G4Analysis::GetBaseName(file) + "_bis." + G4Analysis::GetExtension(file);
      o.file_name = other;
      Warn("Ntuple filename " + file + " is already in use.\nIt will be replaced with : " + other, "G4CsvFileManager", "CreateNtupleFile");
      file = files_->NtupleFileName(o.file_name, o.booking.name);
    }
    if (const CsvFiles::File made = files_->Create(file)) {
      o.ntuple = std::make_unique<CsvNtuple>(made, o.booking);
      ++made_;
    }
  }

  const G4AnalysisManagerState& s_;
  CsvFiles* files_ = nullptr;
  mutable std::vector<NtupleBooking> bookings_;
  std::vector<std::unique_ptr<Open>> open_;
  G4int first_id_ = 0, first_column_ = 0, made_ = 0;
  G4bool locked_ = false, columns_locked_ = false, new_cycle_ = false, commented_ = true, hippo_ = false;
  G4String type_;
};

}  // namespace g4gpu::g4::analysis
