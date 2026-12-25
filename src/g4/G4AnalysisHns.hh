// The histograms and profiles that the analysis manager holds, their csv files and their commands (G4VAnalysisManager.hh, docs/RISK.md V1204).
#pragma once
#include <algorithm>
#include <array>
#include <iomanip>
#include <type_traits>
#include "g4/G4AnalysisFiles.hh"
#include "g4/G4AnalysisHistos.hh"

namespace g4gpu::g4::analysis {

/// What the manager keeps beside a histogram.
struct HnInfo {
  G4String name;
  std::array<G4HnDimensionInformation, 3> dims;
  std::array<G4bool, 3> log_axis{};
  G4bool activation = true, ascii = false;
  G4String file;
};

/// All objects of one kind. @tparam DIM counts the value of a profile as a dimension, as Geant4 does
template <unsigned DIM, typename HT>
class Hns {
 public:
  using Bins = std::array<G4HnDimension, DIM>;
  using Infos = std::array<G4HnDimensionInformation, DIM>;
  static const G4String& Type() { return G4Analysis::GetHnType<HT>(); }
  static constexpr G4bool kProfile = std::is_same<HT, tools::histo::p1d>::value || std::is_same<HT, tools::histo::p2d>::value;
  static constexpr unsigned kAxes = kProfile ? DIM - 1 : DIM;

  Hns(const G4AnalysisManagerState& s, Files& files)
      : s_(s), files_(files), options_("/analysis/" + Type() + "/", "G4HnMessenger"), commands_("/analysis/" + Type() + "/", "G4THnMessenger") {
    AddOptions();
    AddCommands();
  }

  // --- making and filling
  G4int Create(const G4String& name, const G4String& title, const Bins& bins, const Infos& info) {
    if (name.empty()) {
      Warn("Empty " + Type() + " name is not allowed.\n" + Type() + " was not created.", kTools, "CheckName");
      return G4Analysis::kInvalidId;
    }
    if (!Check(bins, info)) { return G4Analysis::kInvalidId; }
    s_.Message(kVL4, "create", Type(), name);
    auto ht = std::make_unique<HT>();
    ht->set_title(title);
    Configure(*ht, bins, info);
    infos_.emplace_back();
    infos_.back().name = name;
    ++active_;
    Describe(*ht, infos_.back(), info);
    pointers_.push_back(ht.get());
    hts_.push_back(std::move(ht));
    locked_ = true;
    const G4int id = first_id_ + static_cast<G4int>(hts_.size()) - 1;
    ids_[name] = id;
    s_.Message(kVL2, "create", Type(), name);
    return id;
  }
  G4bool Set(G4int id, const Bins& bins, const Infos& info) {
    if (!Check(bins, info)) { return false; }
    HT* const ht = Get(id, "", false);
    if (ht == nullptr) { return false; }
    HnInfo& i = infos_[id - first_id_];
    s_.Message(kVL4, "configure", Type(), i.name);
    Configure(*ht, bins, info);
    Describe(*ht, i, info);
    Activate(i, true);
    return true;
  }
  G4bool Fill(G4int id, const std::array<G4double, DIM>& value, G4double weight) {
    const G4int n = id - first_id_;
    if (n < 0 || n >= static_cast<G4int>(hts_.size())) { return Get(id, "Fill" + Type()) != nullptr; }
    const HnInfo& i = infos_[n];
    if (s_.GetIsActivation() && !i.activation) { return false; }
    std::array<G4double, DIM> v;
    for (unsigned d = 0; d < DIM; ++d) { v[d] = i.dims[d].fFcn(value[d] / i.dims[d].fUnit); }
    if constexpr (DIM == 1) { hts_[n]->fill(v[0], weight); }
    if constexpr (DIM == 2) { hts_[n]->fill(v[0], v[1], weight); }
    if constexpr (DIM == 3) { hts_[n]->fill(v[0], v[1], v[2], weight); }
    if (s_.IsVerbose(kVL4)) {
      G4String m = " id " + std::to_string(id);
      for (unsigned d = 0; d < DIM; ++d) {
        const G4String x(1, "xyz"[d]);
        m += x + std::to_string(value[d]) + " " + x + "fcn(" + x + "value/" + x + "xunit) " + std::to_string(v[d]);
      }
      s_.Message(kVL4, "fill", Type(), m + " weight " + std::to_string(weight));
    }
    return true;
  }
  G4bool Scale(G4int id, G4double factor) {
    HT* const ht = Get(id, "", false);
    return ht != nullptr && ht->scale(factor);
  }

  // --- reading back
  HT* GetT(G4int id, G4bool warn, G4bool only_if_active) const {
    HT* const ht = Get(id, "GetT", warn);
    return ht != nullptr && s_.GetIsActivation() && only_if_active && !infos_[id - first_id_].activation ? nullptr : ht;
  }
  std::vector<HT*>& Pointers() { return pointers_; }
  const std::vector<HT*>& Pointers() const { return pointers_; }
  G4int GetId(const G4String& name, G4bool warn) const {
    const auto it = ids_.find(name);
    if (it != ids_.end()) { return it->second; }
    if (warn) { Warn("histogram " + name + " does not exist.", kStore, "GetTId"); }
    return G4Analysis::kInvalidId;
  }
  G4int GetNbins(unsigned d, G4int id) const {
    const HT* const ht = Get(id, "GetNbins");
    return ht == nullptr ? 0 : static_cast<G4int>(ht->get_axis(d).bins());
  }
  /// (A profile has no axis for its value: 11.1.1 reads behind the last one there. Here it is the cut on the value.)
  G4double GetMinValue(unsigned d, G4int id) const { return Limit(d, id, "GetMinValue", false); }
  G4double GetMaxValue(unsigned d, G4int id) const { return Limit(d, id, "GetMaxValue", true); }
  G4double GetWidth(unsigned d, G4int id) const {
    const HT* const ht = Get(id, "GetWidth");
    if (ht == nullptr) { return 0.; }
    const auto n = ht->get_axis(d).bins();
    if (n == 0) {
      Warn("nbins = 0 ! for " + Type(), kTools, "GetWidth");
      return 0.;
    }
    return (ht->get_axis(d).upper_edge() - ht->get_axis(d).lower_edge()) / n;
  }
  G4bool SetTitle(G4int id, const G4String& title) {
    HT* const ht = Get(id, "SetTitle");
    return ht != nullptr && ht->set_title(title);
  }
  G4String GetTitle(G4int id) const {
    const HT* const ht = Get(id, "GetTitle");
    return ht == nullptr ? G4String() : G4String(ht->title());
  }
  G4bool SetAxisTitle(unsigned d, G4int id, const G4String& title) {
    HT* const ht = Get(id, "SetAxisTitle");
    if (ht != nullptr) { ht->add_annotation(TitleKey(d), title); }
    return ht != nullptr;
  }
  G4String GetAxisTitle(unsigned d, G4int id) const {
    const HT* const ht = Get(id, "GetAxisTitle");
    std::string title;
    if (ht != nullptr && !ht->annotation(TitleKey(d), title)) { Warn("Got wrong dimension " + std::to_string(d) + " for " + Type(), kTools, "GetAxisTitle"); }
    return title;
  }

  // --- options
  G4bool SetFirstId(G4int id) {
    if (locked_) {
      Warn("Cannot set FirstId as its value was already used.", "G4BaseAnalysisManager", "SetFirstId");
      return false;
    }
    first_id_ = id;
    return true;
  }
  G4int GetFirstId() const { return first_id_; }
  G4int GetNofHns() const { return static_cast<G4int>(infos_.size()); }
  G4bool IsActive() const { return active_ > 0; }
  G4bool IsAscii() const { return ascii_ > 0; }
  void SetActivation(G4int id, G4bool on) {
    if (HnInfo* const i = Info(id, "SetActivation")) { Activate(*i, on); }
  }
  void SetActivationToAll(G4bool on) {
    for (HnInfo& i : infos_) { Activate(i, on); }
  }
  G4bool GetActivation(G4int id) const {
    const HnInfo* const i = Info(id, "GetActivation");
    return i == nullptr || i->activation;
  }
  void SetAscii(G4int id, G4bool on) {
    HnInfo* const i = Info(id, "SetAscii");
    if (i == nullptr || i->ascii == on) { return; }
    i->ascii = on;
    ascii_ += on ? 1 : -1;
  }
  G4bool GetAscii(G4int id) const {
    const HnInfo* const i = Info(id, "GetAscii");
    return i != nullptr && i->ascii;
  }
  /// Without plotting there is nothing to switch off.
  void SetPlotting(G4int id, G4bool on) {
    if (Info(id, "SetPlotting") != nullptr && on) { RefusePlotting(); }
  }
  void SetPlottingToAll(G4bool on) {
    if (on && !infos_.empty()) { RefusePlotting(); }
  }
  G4bool GetPlotting(G4int id) const {
    Info(id, "GetPlotting");
    return false;
  }
  void SetFileName(G4int id, const G4String& file) {
    if (HnInfo* const i = Info(id, "SetFileName")) { NameFile(*i, file); }
  }
  void SetFileNameToAll(const G4String& file) {
    for (HnInfo& i : infos_) { NameFile(i, file); }
  }
  G4String GetFileName(G4int id) const {
    const HnInfo* const i = Info(id, "GetFileName");
    return i == nullptr ? G4String() : i->file;
  }
  G4String GetName(G4int id) const {
    const HnInfo* const i = Info(id, "GetName");
    return i == nullptr ? G4String() : i->name;
  }
  G4double GetUnit(unsigned d, G4int id) const {
    const HnInfo* const i = Info(id, "GetXUnit");
    return i == nullptr ? 1.0 : i->dims[d].fUnit;
  }
  G4bool SetAxisIsLog(unsigned d, G4int id, G4bool on) {
    HnInfo* const i = Info(id, "SetAxisIsLog");
    if (i != nullptr) { i->log_axis[d] = on; }
    return i != nullptr;
  }
  G4bool GetAxisIsLog(unsigned d, G4int id) const {
    const HnInfo* const i = Info(id, "GetXAxisIsLog");
    return i != nullptr && i->log_axis[d];
  }

  // --- output
  G4bool WriteAll() {
    G4bool good = true;
    for (std::size_t n = 0; n < hts_.size(); ++n) {
      const HnInfo& i = infos_[n];
      if (s_.GetIsActivation() && !i.activation) { continue; }
      CsvFiles* const files = files_.For(i.file);
      if (files == nullptr) {
        Warn("Cannot get file manager for file " + i.file + ".\nWriting " + Type() + " " + i.name + " will be skipped.", kManager, "WriteT");
        continue;
      }
      const G4String kind = i.file.empty() ? " in file " : " in extra file ", name = i.name + (s_.GetCycle() > 0 ? "_v" + std::to_string(s_.GetCycle()) : "");
      G4String file = i.file.empty() ? G4Analysis::GetNameWith(files->GetFileName(), "csv", "") : i.file;
      s_.Message(kVL4, "write", Type(), name + kind + file);
      if (!WriteTo(*files, *hts_[n], name, file)) {
        Warn("Writing " + Type() + " " + name + " to file " + file + " failed.", kManager, "WriteT");
        good = false;
      }
      if (good) { files->SetIsEmpty(file, false); }
      s_.Message(kVL3, "write", Type(), name + " in the " + kind + " file " + file);
    }
    return good;
  }
  /// WriteH1() and its like: one object into a file of its own, at once.
  G4bool WriteOne(G4int id, const G4String& file) {
    const HT* const ht = GetT(id, false, true);
    const G4String big = Big();
    if (ht == nullptr) {
      Warn("Failed to get " + big + " id " + std::to_string(id), "G4GenericAnalysisManager", "Write" + big);
      return false;
    }
    const G4String& name = infos_[id - first_id_].name;
    s_.Message(kVL4, "write", "extra file", file + " with " + Type() + "  " + name);
    if (files_.For(file) == nullptr) {
      Warn("Cannot get file manager for " + file + " .\nWriting " + Type() + " " + name + " failed.", "G4GenericFileManager", "WriteTExtra");
      return false;
    }
    std::ofstream os(file);
    const G4bool good = os.is_open();
    if (good) { Print(os, *ht); }
    s_.Message(kVL1, "write", "extra file", file, good);
    return good;
  }
  /// (11.1.1 writes the third axis of an h3 with the bins of the second.)
  void WriteAscii(std::ostream& os) const {
    if (!IsAscii()) { return; }
    static const char* const heads[] = {"\n \n \t     X \t\t Bin Height", "\n \n \t \t     X \t\t     Y \t\t Bin Height",
                                        "\n \n \t \t \t     X \t\t     Y \t\t     Z \t\t Bin Height", "\n \n \t \t     X \t\t MeanY", "\n \n \t \t     X \t\t     Y \t\t    MeanZ"};
    for (std::size_t n = 0; n < hts_.size(); ++n) {
      if (!infos_[n].ascii) { continue; }
      const HT& h = *hts_[n];
      s_.Message(kVL3, "write on ascii", Type() + "d", infos_[n].name);
      os << "\n  " << kAxes << (kProfile ? "D profile " : "D histogram ") << first_id_ + static_cast<G4int>(n) << ": " << h.title() << heads[kAxes + (kProfile ? 2 : -1)] << std::endl;
      const auto bins = [&](unsigned a) { return static_cast<G4int>(h.get_axis(a).bins()); };
      const auto at = [&](unsigned a, G4int i) { return h.get_axis(a).bin_center(i); };
      for (G4int i = 0; i < bins(0); ++i) {
        if constexpr (kAxes == 1) {
          os << "  " << i << "\t" << at(0, i) << "\t" << h.bin_height(i) << std::endl;
        } else {
          for (G4int j = 0; j < bins(1); ++j) {
            if constexpr (kAxes == 2) {
              os << "  " << i << "\t" << j << "\t" << at(0, i) << "\t" << at(1, j) << "\t" << h.bin_height(i, j) << std::endl;
            } else {
              for (G4int k = 0; k < bins(1); ++k) {
                os << "  " << i << "\t" << j << "\t" << k << "\t" << at(0, i) << "\t" << at(1, j) << "\t" << at(1, k) << "\t" << h.bin_height(i, j, k) << std::endl;
              }
            }
          }
        }
      }
    }
  }
  G4bool List(G4bool only_active) const {
    const std::ios_base::fmtflags flags(G4cout.flags());
    G4cout << Type() << ": " << active_ << " active ";
    if (!only_active) { G4cout << " of " << infos_.size() << " defined "; }
    G4cout << G4endl;
    std::size_t names = 0, titles = 0, entries = 0;
    for (std::size_t n = 0; n < hts_.size(); ++n) {
      names = (std::max)(names, infos_[n].name.size());
      titles = (std::max)(titles, hts_[n]->title().size());
      entries = (std::max)(entries, static_cast<std::size_t>(hts_[n]->entries()));
    }
    const auto width = [](std::size_t v) { return static_cast<int>(std::to_string(v).size()); };
    for (std::size_t n = 0; n < hts_.size(); ++n) {
      if (s_.GetIsActivation() && only_active && !infos_[n].activation) { continue; }
      G4cout << "   id: " << std::setw(width(hts_.size() + first_id_)) << first_id_ + static_cast<G4int>(n) << " name: \"" << std::setw(static_cast<int>(names) + 2)
             << std::left << infos_[n].name + "\"" << " title: \"" << std::setw(static_cast<int>(titles) + 2) << std::left << hts_[n]->title() + "\""
             << " entries: " << std::setw(width(entries)) << hts_[n]->entries();
      if (!only_active) { G4cout << " active: " << std::boolalpha << infos_[n].activation; }
      G4cout << G4endl;
    }
    G4cout.flags(flags);
    return G4cout.good();
  }
  void Reset() {
    for (auto& h : hts_) { h->reset(); }
  }
  void Clear() {
    hts_.clear();
    pointers_.clear();
    infos_.clear();
    ids_.clear();
    locked_ = false;
    s_.Message(kVL2, "clear", Type());
  }

 private:
  static constexpr const char* kTools = "G4THnToolsManager";
  static constexpr const char* kStore = "G4THnManager<T>";
  static constexpr const char* kManager = "G4ToolsAnalysisManager";
  static G4String Big() { return (kProfile ? "P" : "H") + Type().substr(1); }
  static std::string TitleKey(unsigned d) { return std::string("axis_") + "xyz"[d] + ".title"; }
  [[noreturn]] static void RefusePlotting() {
    Refuse(("SetPlotting of the analysis manager for " + Big()).c_str(), "Histograms are not drawn into a postscript file here. The csv file has their bins.");
  }

  HT* Get(G4int id, const G4String& function, G4bool warn = true) const {
    const G4int n = id - first_id_;
    if (n >= 0 && n < static_cast<G4int>(hts_.size())) { return hts_[n].get(); }
    if (warn) { Warn("Histogram " + std::to_string(id) + " does not exist.", kStore, function); }
    return nullptr;
  }
  HnInfo* Info(G4int id, const char* function) const {
    const G4int n = id - first_id_;
    if (n >= 0 && n < static_cast<G4int>(infos_.size())) { return &infos_[n]; }
    Warn(Type() + " histogram " + std::to_string(id) + " does not exist.", "G4HnManager", function);
    return nullptr;
  }
  G4double Limit(unsigned d, G4int id, const char* function, G4bool upper) const {
    const HT* const ht = Get(id, function);
    if (ht == nullptr) { return 0.; }
    if constexpr (kProfile) {
      if (d == kAxes) { return upper ? ht->max_v() : ht->min_v(); }
    }
    return upper ? ht->get_axis(d).upper_edge() : ht->get_axis(d).lower_edge();
  }
  void Activate(HnInfo& i, G4bool on) {
    if (i.activation == on) { return; }
    i.activation = on;
    active_ += on ? 1 : -1;
  }
  void NameFile(HnInfo& i, const G4String& file) {
    if (i.file == file) { return; }
    i.file = file;
    files_.AddFileName(file);
  }

  static G4bool Check(const Bins& bins, const Infos& info) {
    G4bool good = true;
    for (unsigned d = 0; d < kAxes; ++d) { good &= G4Analysis::CheckDimension(d, bins[d], info[d]); }
    if (kProfile) { good &= G4Analysis::CheckMinMax(bins[DIM - 1].fMinValue, bins[DIM - 1].fMaxValue); }
    return good;
  }
  /// Bins of equal width where all axes have them, else the edges of all axes.
  static void Configure(HT& ht, Bins b, const Infos& info) {
    G4bool linear = true;
    for (unsigned d = 0; d < kAxes; ++d) {
      G4Analysis::Update(b[d], info[d]);
      linear &= info[d].fBinScheme == G4BinScheme::kLinear;
    }
    const auto with = [&](auto... cut) {
      if constexpr (kAxes == 1) {
        linear ? ht.configure(b[0].fNBins, b[0].fMinValue, b[0].fMaxValue, cut...) : ht.configure(b[0].fEdges, cut...);
      } else if constexpr (kAxes == 2) {
        linear ? ht.configure(b[0].fNBins, b[0].fMinValue, b[0].fMaxValue, b[1].fNBins, b[1].fMinValue, b[1].fMaxValue, cut...) : ht.configure(b[0].fEdges, b[1].fEdges, cut...);
      } else {
        linear ? ht.configure(b[0].fNBins, b[0].fMinValue, b[0].fMaxValue, b[1].fNBins, b[1].fMinValue, b[1].fMaxValue, b[2].fNBins, b[2].fMinValue, b[2].fMaxValue)
               : ht.configure(b[0].fEdges, b[1].fEdges, b[2].fEdges);
      }
    };
    if constexpr (kProfile) {
      G4HnDimension& v = b[DIM - 1];
      G4Analysis::UpdateValues(v, info[DIM - 1]);
      if (v.fMinValue != 0. || v.fMaxValue != 0.) { return with(v.fMinValue, v.fMaxValue); }
    }
    with();
  }
  static void Describe(HT& ht, HnInfo& i, const Infos& info) {
    for (unsigned d = 0; d < DIM; ++d) {
      const G4bool f = info[d].fFcnName != "none", u = info[d].fUnitName != "none";
      ht.add_annotation(TitleKey(d), (f ? " " + info[d].fFcnName + "(" : G4String()) + (u ? " [" + info[d].fUnitName + "]" : G4String()) + (f ? ")" : ""));
      i.dims[d] = info[d];
    }
  }

  /// @param file goes in as the name that was asked for and comes out as the file that was written
  static G4bool WriteTo(CsvFiles& files, const HT& ht, const G4String& name, G4String& file) {
    if (file.empty()) {
      G4cerr << "!!! Csv file name not defined." << G4endl << "!!! Write " << name << " failed." << G4endl;
      return false;
    }
    file = files.WithCycle(file);
    CsvFiles::File os = files.Get(file);
    if (!os) {
      const G4String own = files.HnFileName(Type(), name);
      os = files.Create(own);
      if (!os) {
        Warn("Failed to get Csv file " + file, "G4CsvHnFileManager", "Write");
        return false;
      }
      file = own;
    }
    Print(*os, ht);
    return true;
  }
  static void Print(std::ostream& os, const HT& h) {
    os << "#class " << h.s_cls() << std::endl << "#title " << h.title() << std::endl << "#dimension " << h.dimension() << std::endl;
    for (unsigned a = 0; a < h.dimension(); ++a) {
      const auto& x = h.get_axis(a);
      if (x.m_fixed) {
        os << "#axis fixed " << x.m_number_of_bins << " " << x.m_minimum_value << " " << x.m_maximum_value;
      } else {
        os << "#axis edges";
        for (double e : x.m_edges) { os << " " << e; }
      }
      os << std::endl;
    }
    if (!h.in_range_planes_xyw().empty()) {
      os << "#planes_Sxyw";
      for (double p : h.in_range_planes_xyw()) { os << " " << p; }
      os << std::endl;
    }
    for (const auto& a : h.annotations()) { os << "#annotation " << a.first << " " << a.second << std::endl; }
    if constexpr (kProfile) {
      os << "#cut_v " << (h.cut_v() ? "true" : "false") << std::endl << "#min_v " << h.min_v() << std::endl << "#max_v " << h.max_v() << std::endl;
    }
    os << "#bin_number " << h.get_bins() << std::endl << "entries,Sw,Sw2";
    if (kProfile) { os << ",Svw,Sv2w"; }
    for (unsigned a = 0; a < h.dimension(); ++a) { os << ",Sxw" << a << ",Sx2w" << a; }
    os << std::endl;
    for (unsigned i = 0; i < h.get_bins(); ++i) {
      os << h.bins_entries()[i] << "," << h.bins_sum_w()[i] << "," << h.bins_sum_w2()[i];
      if (kProfile) { os << "," << h.bins_sum_vw()[i] << "," << h.bins_sum_v2w()[i]; }
      for (unsigned a = 0; a < h.dimension(); ++a) { os << "," << h.bins_sum_xw()[i][a] << "," << h.bins_sum_x2w()[i][a]; }
      os << std::endl;
    }
  }

  // --- commands
  void AddOptions() {
    using C = Commands;
    const G4String object = Type().substr(1, 1) + "D profile", what = kProfile ? object : Type().substr(1, 1) + "D histogram";
    const auto option = [&](const G4String& name, const G4String& guidance, const G4String& parameter, void (Hns::*set)(G4int, G4bool)) {
      G4UIcommand& c = options_.Add(name, guidance + what, [this, set](const C::Words& w) { (this->*set)(C::Int(w[0]), C::Bool(w[1])); });
      C::Id(c, "id", "Histogram id");
      C::Parameter(c, parameter, 'b', true, what + " " + parameter + " option").SetDefaultValue("true");
    };
    option("setAscii", "Print  on ascii file the ", "hnAscii", &Hns::SetAscii);
    option("setActivation", "Set activation to the ", "hnActivation", &Hns::SetActivation);
    options_.Add<G4UIcmdWithABool>("setActivationToAll", "Set activation to all" + what, [this](const C::Words& w) { SetActivationToAll(C::Bool(w[0])); })
        .SetParameterName("Activation", false);
    option("setPlotting", "(In)Activate batch plotting of the  ", "hnPlotting", &Hns::SetPlotting);
    options_.Add<G4UIcmdWithABool>("setPlottingToAll", "(In)Activate batch plotting of all " + what, [this](const C::Words& w) { SetPlottingToAll(C::Bool(w[0])); })
        .SetParameterName("Plotting", false);
    G4UIcommand& file = options_.Add("setFileName", "Set the output file name for the " + what, [this](const C::Words& w) { SetFileName(C::Int(w[0]), w[1]); });
    C::Id(file, "id", "Histogram id");
    C::Parameter(file, "hnFileName", 's', false, what + " output file name");
    options_.Add<G4UIcmdWithAString>("setFileNameToAll", "Set output file name for all  " + what, [this](const C::Words& w) { SetFileNameToAll(w[0]); })
        .SetParameterName("FileName", false);
  }
  /// The parameters of one dimension. @param for_create there even the first three may be left out
  static void AddDimension(G4UIcommand& c, unsigned d, G4bool for_create) {
    using C = Commands;
    const G4String axis(1, "xyz"[d]), reset = "Can be reset with /analysis/hn/set command";
    const G4bool value = kProfile && d == DIM - 1;
    if (!value) { C::Parameter(c, axis + "nBins", 'i', for_create, "Number of " + axis + "-bins (default = 100)\n" + reset).SetDefaultValue(100); }
    C::Parameter(c, axis + "valMin", 'd', for_create, "Minimum " + axis + "-value, expressed in unit (default = 0.)\n" + reset).SetDefaultValue(0.);
    C::Parameter(c, axis + "valMax", 'd', for_create, "Maximum " + axis + "-value, expressed in unit (default = 1.)\n" + reset).SetDefaultValue(1.);
    C::Parameter(c, axis + "valUnit", 's', true, "The unit applied to filled " + axis + "-values and \n" + reset).SetDefaultValue("none");
    G4UIparameter& fcn = C::Parameter(c, axis + "valFcn", 's', true,
                                      "The function applied to filled " + axis + "-values (log, log10, exp, none).\n"
                                      "Note that the unit parameter cannot be omitted in this case,\nbut none value should be used instead.");
    fcn.SetParameterCandidates("log log10 exp none");
    fcn.SetDefaultValue("none");
    if (value) { return; }
    G4UIparameter& scheme = C::Parameter(c, axis + "valBinScheme", 's', true,
                                         "The binning scheme (linear, log).\nNote that the unit and fcn parameters cannot be omitted in this case,\n"
                                         "but none value should be used instead.");
    scheme.SetParameterCandidates("linear log");
    scheme.SetDefaultValue("linear");
  }
  /// Reads one dimension from the word @p at and the following ones.
  static void Read(unsigned d, const Commands::Words& w, std::size_t& at, G4HnDimension& bins, G4HnDimensionInformation& info) {
    const G4bool value = kProfile && d == DIM - 1;
    const G4int n = value ? 0 : Commands::Int(w[at++]);
    bins = G4HnDimension(n, G4UIcommand::ConvertToDouble(w[at]), G4UIcommand::ConvertToDouble(w[at + 1]));
    at += 2;
    info = value ? G4HnDimensionInformation(w[at], w[at + 1]) : G4HnDimensionInformation(w[at], w[at + 1], w[at + 2]);
    at += value ? 2 : 3;
    bins.fMinValue *= info.fUnit;
    bins.fMaxValue *= info.fUnit;
  }
  void AddCommands() {
    using C = Commands;
    const G4String object = std::to_string(kAxes) + (kProfile ? "D profile " : "D histogram");
    const auto read = [](const C::Words& w, std::size_t at, Bins& b, Infos& i) {
      for (unsigned d = 0; d < DIM; ++d) { Read(d, w, at, b[d], i[d]); }
    };
    G4UIcommand& create = commands_.Add("create", "Create " + object, [this, read](const C::Words& w) {
      Bins b;
      Infos i;
      read(w, 2, b, i);
      Create(w[0], w[1], b, i);
    });
    C::Parameter(create, "name", 's', false, "Histogram name (label)");
    C::Parameter(create, "title", 's', false, "Histogram title");
    G4UIcommand& set = commands_.Add("set", "Set " + object, [this, read](const C::Words& w) {
      Bins b;
      Infos i;
      read(w, 1, b, i);
      Set(C::Int(w[0]), b, i);
    });
    C::Id(set, "id", "Histogram id");
    set.SetGuidance("\n  nbins; valMin; valMax; unit; function; binScheme");
    for (unsigned d = 0; d < DIM; ++d) {
      AddDimension(create, d, true);
      AddDimension(set, d, false);
    }
    for (unsigned d = 0; d < DIM; ++d) {
      const G4String axis(1, "XYZ"[d]);
      G4UIcommand& c = commands_.Add("set" + axis, "Set " + axis + " parameters for the " + object, [this, d](const C::Words& w) {
        G4HnDimension b;
        G4HnDimensionInformation i;
        std::size_t at = 1;
        set_axis_id_[d] = C::Int(w[0]);
        Read(d, w, at, b, i);
        if (d > 0 && set_axis_id_[d - 1] != set_axis_id_[d]) {
          return Warn("Command setX, setY, setZ must be called successively in this order.\nCommand was ignored.", "G4THnMessenger", "SetNewValue");
        }
        if (d == DIM - 1) { Set(set_axis_id_[d], Bins(), Infos()); }  // 11.1.1's fault: what was read is not used
      });
      C::Id(c, "id", "Histogram id");
      c.SetGuidance("\n  n" + axis + "bins; " + axis + "valMin; " + axis + "valMax; " + axis + "unit; " + axis + "function; " + axis + "binScheme");
      AddDimension(c, d, false);
    }
    G4UIcommand& title = commands_.Add("setTitle", "Set title for the " + object, [this](const C::Words& w) { SetTitle(C::Int(w[0]), w[1]); });
    C::Id(title, "id", "Histogram id");
    C::Parameter(title, "title", 's', true, object + " title").SetDefaultValue("none");
    for (unsigned d = 0; d < (DIM < 3 ? DIM + 1 : 3); ++d) {
      const G4String axis(1, "XYZ"[d]);
      G4UIcommand& name =
          commands_.Add("set" + axis + "axis", "Set " + axis + "-axis title for the " + object, [this, d](const C::Words& w) { SetAxisTitle(d, C::Int(w[0]), w[1]); });
      C::Id(name, "id", "Histogram id");
      C::Parameter(name, "axis", 's', false, object + " " + axis + "-axis title");
      G4UIcommand& log = commands_.Add("set" + axis + "axisLog", "Activate " + axis + "-axis  log scale for plotting of the " + object,
                                       [this, d](const C::Words& w) { SetAxisIsLog(d, C::Int(w[0]), C::Bool(w[1])); });
      C::Id(log, "id", "Histogram id");
      C::Parameter(log, "axis", 'b', false, object + " " + axis + "-axis log scale");
    }
    G4UIcommand& list = commands_.Add("list", "List all/activate " + object, [this](const C::Words& w) { List(C::Bool(w[0])); });
    list.AvailableForStates(G4State_Idle, G4State_GeomClosed, G4State_EventProc);
    C::Parameter(list, "onlyIfActive", 'b', true, "Option whether to list only active objects").SetDefaultValue("true");
  }

  const G4AnalysisManagerState& s_;
  Files& files_;
  std::vector<std::unique_ptr<HT>> hts_;
  std::vector<HT*> pointers_;
  mutable std::vector<HnInfo> infos_;
  std::map<G4String, G4int> ids_;
  G4int first_id_ = 0, active_ = 0, ascii_ = 0;
  G4bool locked_ = false;
  std::array<G4int, DIM> set_axis_id_{};
  Commands options_, commands_;
};

}  // namespace g4gpu::g4::analysis
