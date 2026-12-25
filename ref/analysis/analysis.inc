// Small programs that use the analysis manager as programs for Geant4 do. This file is compiled against Geant4 11.1.1 (g4_analysis.cc) and here (tests/test_analysis.cu);
// what they print and every file that they leave behind is compared line by line. Each case is a process of its own in a directory of its own, since the manager lives as long
// as its program and writes its last files when that ends.
namespace analysis_cases {

/// Warnings with their place and their words, without the frame that Geant4 draws around them.
struct Words : G4VExceptionHandler {
  G4bool Notify(const char* origin, const char* code, G4ExceptionSeverity severity, const char* text) override {
    std::printf("! %s %s %d: %s\n", origin, code, static_cast<int>(severity), text);
    return severity == FatalException;
  }
};

inline void say(const char* what, double v) { std::printf("%s %.17g\n", what, v); }
inline void say(const char* what, const G4String& v) { std::printf("%s \"%s\"\n", what, v.c_str()); }
inline void command(const char* line) { std::printf("> %s\n= %d\n", line, static_cast<int>(G4UImanager::GetUIpointer()->ApplyCommand(line))); }

/// Numbers that are the same everywhere: no generator of the library's own.
inline double number(int i) {
  const double x = 0.6180339887498949 * (i + 1);
  return x - static_cast<int>(x);
}

inline void files() {
  auto* a = G4AnalysisManager::Instance();
  a->SetDefaultFileType("csv");
  say("h1", a->CreateH1("edep", "Edep in absorber", 10, 0., 5. * MeV, "MeV"));
  say("h1", a->CreateH1("log", "a function", 8, 1. * keV, 1. * MeV, "keV", "log10"));
  say("h1", a->CreateH1("bins", "log bins", 6, 1., 1000., "none", "none", "log"));
  say("h1", a->CreateH1("exp", "another", 4, -1., 1., "none", "exp"));
  say("h2", a->CreateH2("xy", "a plane", 4, -10. * cm, 10. * cm, 3, -1. * m, 1. * m, "mm", "cm"));
  say("h2", a->CreateH2("mixed", "one axis with log bins", 3, 1., 100., 2, 0., 1., "none", "none", "none", "none", "log", "linear"));
  say("h3", a->CreateH3("xyz", "a box", 2, 0., 1., 3, 0., 3., 2, -1., 1., "mm", "mm", "mm", "none", "none", "none", "linear", "linear", "linear"));
  say("p1", a->CreateP1("prof", "a profile", 5, 0., 1., 0., 0.8, "none", "none"));
  say("p1", a->CreateP1("free", "without a cut", 5, 0., 1.));
  say("p2", a->CreateP2("prof2", "a profile of two", 2, 0., 1., 2, 0., 1., 0.1, 0.9, "none", "none", "none"));
  say("open", a->OpenFile("run"));
  for (int i = 0; i < 200; ++i) {
    const double x = number(i), y = number(3 * i + 1), z = number(7 * i + 2), w = 0.5 + number(5 * i);
    a->FillH1(0, 6. * x * MeV - 0.5 * MeV);
    a->FillH1(1, 0.5 * keV * std::pow(3000., x), w);
    a->FillH1(2, 0.5 * std::pow(4000., y), w);
    a->FillH1(3, 3. * z - 1.5);
    a->FillH2(0, 30. * cm * (x - 0.5), 2.4 * m * (y - 0.5), w);
    a->FillH2(1, std::pow(150., x), y);
    a->FillH3(0, x * mm, 3.5 * y * mm, (2.2 * z - 1.1) * mm, w);
    a->FillP1(0, x, y, w);
    a->FillP1(1, 1.2 * x, z);
    a->FillP2(0, x, y, z, w);
  }
  say("not there", a->FillH1(17, 1.));
  say("not there", a->FillH3(3, 1., 1., 1.));
  a->ScaleH1(1, 1. / 200);
  a->ScaleP1(1, 2.);
  say("not there", a->ScaleH2(9, 2.));
  say("write", a->Write());
  say("close", a->CloseFile());
  say("empty now", a->GetH1(0)->entries());
}

inline void reading() {
  auto* a = G4AnalysisManager::Instance();
  a->CreateH1("a", "one", 7, 0., 3.);
  a->CreateH2("b", "two", 3, 0., 1., 4, 0., 2.);
  a->CreateH3("c", "three", 2, 0., 1., 2, 0., 1., 2, 0., 1.);
  a->CreateP1("d", "four", 3, 0., 1., 0.1, 1.7);
  a->CreateP2("e", "five", 2, 0., 1., 2, 0., 1.);
  for (int i = 0; i < 100; ++i) {
    const double x = number(i), y = number(3 * i + 1), z = number(7 * i + 2), w = 0.5 + number(5 * i);
    a->FillH1(0, 4. * x - 0.5, w);
    a->FillH2(0, 1.1 * x, 2.2 * y, w);
    a->FillH3(0, x, 1.1 * y, z, w);
    a->FillP1(0, x, 2. * y, w);
    a->FillP2(0, x, y, z, w);
  }
  for (int pass = 0; pass < 2; ++pass) {
    const auto* h = a->GetH1(0);
    say("title", G4String(h->title()));
    for (double v : {double(h->entries()), double(h->all_entries()), double(h->extra_entries()), h->mean(), h->rms(), h->sum_bin_heights(), h->sum_all_bin_heights(),
                     h->sum_extra_bin_heights(), h->min_bin_height(), h->max_bin_height(), h->equivalent_bin_entries(), double(h->dimension())}) {
      say("h1", v);
    }
    for (int i = -3; i < 9; ++i) {
      for (double v : {double(h->bin_entries(i)), h->bin_height(i), h->bin_error(i), h->bin_center(i), h->bin_mean(i), h->bin_rms(i), h->axis().bin_lower_edge(i),
                       h->axis().bin_upper_edge(i), h->axis().bin_width(i)}) {
        say("bin", v);
      }
    }
    for (double x : {-1., 0., 1.5, 3., 4.}) { say("index", h->coord_to_index(x)); }
    const auto* b = a->GetH2(0);
    for (double v : {double(b->entries()), b->mean_x(), b->mean_y(), b->rms_x(), b->rms_y(), b->Sxyw(), b->bin_height(1, 1), b->bin_error(1, 2), b->bin_height(0, 9),
                     double(b->bin_entries_x(1)), b->bin_height_x(1), b->bin_height_y(2), b->bin_mean_x(1, 1), b->bin_rms_y(1, 1)}) {
      say("h2", v);
    }
    const auto* c = a->GetH3(0);
    for (double v : {double(c->entries()), c->mean_x(), c->mean_y(), c->mean_z(), c->rms_x(), c->rms_y(), c->rms_z(), c->bin_height(1, 0, 1), c->bin_error(0, 1, 1)}) { say("h3", v); }
    const auto* d = a->GetP1(0);
    for (double v : {double(d->entries()), d->mean(), d->rms(), d->bin_height(1), d->bin_error(1), d->bin_rms_value(2), d->bin_Svw(0), d->bin_Sv2w(0), d->min_v(), d->max_v()}) {
      say("p1", v);
    }
    const auto* e = a->GetP2(0);
    for (double v : {double(e->entries()), e->mean_x(), e->rms_y(), e->bin_height(1, 0), e->bin_error(0, 1), e->bin_rms_value(1, 1), double(e->cut_v())}) { say("p2", v); }
    a->ScaleH1(0, 0.25);
    a->GetH2(0)->scale(3.);
    a->ScaleH3(0, 2.);
    a->ScaleP1(0, 4.);
    a->ScaleP2(0, 0.1);
  }
  tools::histo::h1d sum(*a->GetH1(0));
  sum.add(*a->GetH1(0));
  sum.fill(1.5, 2.);
  say("sum", sum.mean());
  say("sum", sum.bin_height(3));
  double sw = 0, sw2 = 0;
  sum.get_Sw_Sw2(sw, sw2);
  say("sum", sw);
  say("sum", sw2);
  for (auto it = a->BeginH1(); it != a->EndH1(); ++it) { say("walk", G4String((*it)->title())); }
  a->CreateH1("log", "edges of log bins", 7, 0.3, 700., "none", "none", "log");
  a->CreateH2("mixed", "and of even ones beside them", 3, 1., 100., 9, 0.1, 1., "none", "none", "none", "none", "log", "linear");
  for (double v : a->GetH1(1)->axis().edges()) { say("edge", v); }
  for (double v : a->GetH2(1)->axis_x().edges()) { say("edge", v); }
  for (double v : a->GetH2(1)->axis_y().edges()) { say("edge", v); }
}

inline void getters() {
  auto* a = G4AnalysisManager::Instance();
  say("first", a->SetFirstHistoId(1));
  say("first", a->SetFirstProfileId(5));
  a->CreateH1("a", "one", 7, 0., 3. * cm, "cm");
  a->CreateH2("b", "two", 3, 0., 1. * keV, 4, 1., 2., "keV", "none", "none", "log10");
  a->CreateH3("c", "three", 2, 0., 1., 3, 0., 1., 4, 0., 1., "none", "cm");
  say("p1", a->CreateP1("d", "four", 3, 0., 1., 0.1, 1.7));
  a->CreateP2("e", "five", 2, 0., 1., 2, 0., 1., 0., 4.);
  say("late", a->SetFirstHistoId(3));
  say("late", a->SetFirstP2Id(3));
  for (double v : {double(a->GetFirstH1Id()), double(a->GetFirstH2Id()), double(a->GetFirstH3Id()), double(a->GetFirstP1Id()), double(a->GetFirstP2Id()), double(a->GetFirstNtupleId()),
                   double(a->GetNofH1s()), double(a->GetNofP2s()), double(a->GetNofNtuples())}) {
    say("count", v);
  }
  say("id", a->GetH1Id("a"));
  say("id", a->GetH1Id("b"));
  say("id", a->GetH1Id("b", false));
  for (int id : {1, 2}) {
    for (double v : {double(a->GetH1Nbins(id)), a->GetH1Xmin(id), a->GetH1Xmax(id), a->GetH1Width(id), a->GetH1Unit(id), double(a->GetH1Activation(id)), double(a->GetH1Ascii(id)),
                     double(a->GetH1Plotting(id)), double(a->GetH1XAxisIsLog(id))}) {
      say("h1", v);
    }
    for (double v : {double(a->GetH2Nxbins(id)), double(a->GetH2Nybins(id)), a->GetH2Xmin(id), a->GetH2Xmax(id), a->GetH2Ymin(id), a->GetH2Ymax(id), a->GetH2XWidth(id), a->GetH2YWidth(id),
                     a->GetH2XUnit(id), a->GetH2YUnit(id)}) {
      say("h2", v);
    }
    for (const G4String& s : {a->GetH1Name(id), a->GetH2Name(id)}) {
      say("text", s);
    }
    say("h1", a->SetH1Title(id, "another title"));
    if (id == 2) { continue; }  // 11.1.1 crashes when it is asked for a title that is not there
    say("text", a->GetH1Title(id));
    say("text", a->GetH3Title(id));
    say("text", a->GetH2XAxisTitle(id));
    say("text", a->GetH2YAxisTitle(id));
    say("text", a->GetH3YAxisTitle(id));
    say("h1", a->SetH1XAxisTitle(id, "x of it"));
    say("h1", a->SetH1YAxisTitle(id, "y of it"));
    say("h1", a->SetH1XAxisIsLog(id, true));
    say("h1", a->GetH1XAxisIsLog(id));
    say("h2", a->SetH2ZAxisTitle(id, "z of it"));
    say("h1", a->GetH1Title(id));
    say("h1", a->GetH1XAxisTitle(id));
    say("h1", a->GetH1YAxisTitle(id));
    say("h2", a->GetH2ZAxisTitle(id));
    say("there", a->GetH1(id) != nullptr);
    say("there", a->GetH2(id, false) != nullptr);
  }
  for (double v : {double(a->GetH3Nxbins(1)), double(a->GetH3Nybins(1)), double(a->GetH3Nzbins(1)), a->GetH3YUnit(1), a->GetH3Ymax(1), a->GetH3ZWidth(1), double(a->GetP1Nbins(5)),
                   a->GetP1Xmax(5), a->GetP1XWidth(5), a->GetP1YUnit(5), double(a->GetP2Nxbins(5)), a->GetP2Ymax(5), a->GetP2YWidth(5), a->GetP2ZUnit(5)}) {
    say("more", v);
  }
  say("p1", a->GetP1Name(5));
  say("p2", a->GetP2Title(5));
  say("type", a->GetType());
  say("type", a->GetFileType());
  say("name", a->GetFileName());
  say("default", a->GetDefaultFileType());
  say("dir", a->GetHistoDirectoryName());
  say("compression", a->GetCompressionLevel());
  say("verbose", a->GetVerboseLevel());
  say("active", a->IsActive());
  say("activation", a->GetActivation());
  say("open", a->IsOpenFile());
  say("ascii", a->IsAscii());
  say("instance", G4AnalysisManager::IsInstance());
}

/// What a program can ask for that is not a histogram.
inline void refused() {
  auto* a = G4AnalysisManager::Instance();
  const std::vector<G4double> edges{1., 2., 4., 8.}, none;
  say("empty name", a->CreateH1("", "x", 10, 0., 1.));
  say("no bins", a->CreateH1("a", "x", 0, 0., 1.));
  say("no range", a->CreateH1("a", "x", 5, 1., 1.));
  say("log of 0", a->CreateH1("a", "x", 5, 0., 1., "none", "log"));
  say("log bins from 0", a->CreateH1("a", "x", 5, 0., 1., "none", "none", "log"));
  say("both", a->CreateH1("a", "x", 5, 1., 10., "none", "log10", "log"));
  say("edges", a->CreateH1("a", "x", edges));
  say("edges", a->CreateH1("a", "x", none));
  say("edges", a->CreateH2("a", "x", edges, edges));
  say("edges", a->CreateP1("a", "x", edges));
  say("function", a->CreateH1("f", "x", 5, 0., 1., "none", "sinh"));
  say("scheme", a->CreateH1("g", "x", 5, 0., 1., "none", "none", "odd"));
  say("two", a->CreateH2("h", "x", 5, 3., 1., 0, 0., 1.));
  say("cut", a->CreateP1("p", "x", 5, 0., 1., 3., 1.));
  say("same name", a->CreateH1("f", "again", 5, 0., 1.));
  say("same name", a->GetH1Id("f"));
  say("set", a->SetH1(0, 3, 0., 9.));
  say("set", a->SetH1(9, 3, 0., 9.));
  say("set", a->SetH1(0, 0, 0., 9.));
  say("set", a->SetH1(0, edges));
  say("bins", a->GetH1Nbins(0));
  say("bins", a->GetH1(0)->axis().upper_edge());
}

inline void odd_unit() { say("unit", G4AnalysisManager::Instance()->CreateH1("u", "x", 5, 0., 1., "parrot")); }

inline void cycles() {
  auto* a = G4AnalysisManager::Instance();
  a->CreateH1("a", "one", 3, 0., 1.);
  a->CreateNtuple("t", "rows");
  a->CreateNtupleDColumn("x");
  a->FinishNtuple();
  a->OpenFile("c.csv");
  for (int run = 0; run < 3; ++run) {
    for (int i = 0; i < 4; ++i) {
      a->FillH1(0, number(i + run));
      a->FillNtupleDColumn(0, number(i + run));
      a->AddNtupleRow();
    }
    say("write", a->Write());
    if (run == 1) { say("reset", a->Reset()); }
  }
  say("close", a->CloseFile(false));
  say("kept", a->GetH1(0)->entries());
  say("again", a->OpenFile("c2.csv"));
  a->FillH1(0, 0.5);
  a->FillNtupleDColumn(0, 0.25);
  a->AddNtupleRow();
  a->Write();
  a->CloseFile();
  say("same file again", a->OpenFile("c.csv"));
  say("open already", a->OpenFile("d.csv"));
  say("name", a->GetFileName());
  a->FillH1(0, 0.5);
  a->Write();
  a->CloseFile();
}

inline void ntuples() {
  auto* a = G4AnalysisManager::Instance();
  static std::vector<int> i;
  static std::vector<float> f;
  static std::vector<double> d;
  static std::vector<std::string> s;
  a->SetNtupleMerging(true);
  say("first", a->SetFirstNtupleId(1));
  say("first", a->SetFirstNtupleColumnId(1));
  say("no ntuple", a->CreateNtupleDColumn("x"));
  say("id", a->CreateNtuple("main", "of all kinds"));
  say("column", a->CreateNtupleIColumn("i"));
  say("column", a->CreateNtupleFColumn("f"));
  say("column", a->CreateNtupleDColumn("d"));
  say("column", a->CreateNtupleSColumn("s"));
  a->FinishNtuple();
  say("id", a->CreateNtuple("vectors", "of the program's own"));
  say("column", a->CreateNtupleIColumn("n"));
  say("column", a->CreateNtupleIColumn("vi", i));
  say("column", a->CreateNtupleFColumn("vf", f));
  say("column", a->CreateNtupleDColumn(2, "vd", d));
  say("column", a->CreateNtupleSColumn(2, "vs", s));
  a->FinishNtuple(2);
  say("id", a->CreateNtuple("twice", "one name two times"));
  a->CreateNtupleDColumn("x");
  a->CreateNtupleDColumn("x");
  a->FinishNtuple();
  say("id", a->CreateNtuple("empty", "without rows"));
  a->CreateNtupleDColumn("x");
  a->FinishNtuple();
  say("id", a->CreateNtuple("", "without a name"));
  say("column", a->CreateNtupleDColumn(1, ""));
  say("column", a->CreateNtupleDColumn(9, "x"));
  say("late", a->SetFirstNtupleId(3));
  say("late", a->SetFirstNtupleColumnId(3));
  say("count", a->GetNofNtuples());
  a->SetDefaultFileType("csv");
  say("open", a->OpenFile("t"));
  say("count", a->GetNofNtuples());
  for (int n = 0; n < 5; ++n) {
    a->FillNtupleIColumn(1, n);
    a->FillNtupleFColumn(2, static_cast<G4float>(number(n)));
    if (n != 3) { a->FillNtupleDColumn(3, 1e6 * number(n)); }
    a->FillNtupleSColumn(4, n % 2 != 0 ? "odd" : "a, b");
    say("row", a->AddNtupleRow());
    i.push_back(n * n);
    f.push_back(static_cast<float>(number(n)));
    d.assign(n, 1. / (n + 1));
    s.push_back("w" + std::to_string(n));
    a->FillNtupleIColumn(2, 1, n);
    say("row", a->AddNtupleRow(2));
  }
  say("vector", a->FillNtupleIColumn(2, 2, 1));
  say("kind", a->FillNtupleIColumn(3, 1));
  say("kind", a->FillNtupleDColumn(1, 1.5));
  say("kind", a->FillNtupleSColumn(1, "word"));
  say("column", a->FillNtupleDColumn(5, 1.5));
  say("column", a->FillNtupleDColumn(0, 1.5));
  say("ntuple", a->FillNtupleDColumn(7, 1, 1.5));
  say("ntuple", a->AddNtupleRow(7));
  say("twice", a->FillNtupleDColumn(3, 1, 1.5));
  say("twice", a->AddNtupleRow(3));
  say("after opening", a->CreateNtuple("late", "made with an open file"));
  a->CreateNtupleDColumn("x");
  a->FinishNtuple();
  a->FillNtupleDColumn(5, 1, 0.125);
  a->AddNtupleRow(5);
  a->ListNtuple(false);
  a->Write();
  a->CloseFile();
  say("closed", a->AddNtupleRow());
  say("closed", a->FillNtupleIColumn(1, 1));
}

inline void activation() {
  auto* a = G4AnalysisManager::Instance();
  a->SetVerboseLevel(1);
  for (int n = 0; n < 3; ++n) { a->CreateH1("h" + std::to_string(n), "title " + std::to_string(n), 2, 0., 1.); }
  a->CreateP1("p", "profile", 2, 0., 1.);
  for (int n = 0; n < 2; ++n) {
    a->CreateNtuple("t" + std::to_string(n), "rows " + std::to_string(n));
    a->CreateNtupleIColumn("n");
    a->FinishNtuple();
  }
  say("active", a->IsActive());
  a->SetH1Activation(1, false);
  a->SetH1Activation(8, false);
  a->SetNtupleActivation(1, false);
  a->SetNtupleActivation(6, false);
  say("active", a->IsActive());
  a->List();
  a->SetActivation(true);
  a->List();
  a->List(false);
  a->OpenFile("a.csv");
  for (int n = 0; n < 3; ++n) { say("fill", a->FillH1(n, 0.25)); }
  say("there", a->GetH1(1) != nullptr);
  say("there", a->GetH1(1, true, false) != nullptr);
  for (int n = 0; n < 2; ++n) {
    say("ntuple", a->GetNtupleActivation(n));
    say("fill", a->FillNtupleIColumn(n, 0, 1));
    say("row", a->AddNtupleRow(n));
  }
  a->List();
  a->List(false);
  a->Write();
  a->SetH1Activation(false);
  a->SetH2Activation(false);
  a->SetP1Activation(0, false);
  say("active", a->IsActive());
  say("set", a->SetH1(0, 4, 0., 2.));
  say("active", a->GetH1Activation(0));
  a->SetNtupleActivation(true);
  say("ntuple", a->GetNtupleActivation(1));
  a->CloseFile();
}

inline void ascii() {
  auto* a = G4AnalysisManager::Instance();
  a->SetFirstHistoId(1);
  a->CreateH1("h1", "one", 3, 0., 1.);
  a->CreateH1("h1b", "not this", 3, 0., 1.);
  a->CreateH1("h1c", "but this", 3, 0., 1.);
  a->CreateH2("h2", "two", 2, 0., 1., 3, 0., 1.);
  a->CreateH3("h3", "three", 2, 0., 1., 2, 0., 1., 2, 0., 2.);
  a->CreateP1("p1", "four", 3, 0., 1.);
  a->CreateP2("p2", "five", 2, 0., 1., 2, 0., 1.);
  a->SetH1Ascii(1, true);
  a->SetH1Ascii(2, true);
  a->SetH1Ascii(2, false);
  a->SetH1Ascii(3, true);
  a->SetH1Ascii(7, true);
  a->SetH2Ascii(1, true);
  a->SetH3Ascii(1, true);
  a->SetP1Ascii(0, true);
  a->SetP2Ascii(0, true);
  say("ascii", a->IsAscii());
  say("ascii", a->GetH1Ascii(2));
  a->OpenFile("run.csv");
  for (int i = 0; i < 50; ++i) {
    const double x = number(i), y = number(3 * i + 1), z = number(7 * i + 2);
    a->FillH1(1, x);
    a->FillH1(3, y, z);
    a->FillH2(1, x, y);
    a->FillH3(1, x, y, z);
    a->FillP1(0, x, y);
    a->FillP2(0, x, y, z);
  }
  a->Write();
  a->CloseFile();
}

inline void commands() {
  auto* a = G4AnalysisManager::Instance();
  command("/analysis/h1/create");
  command("/analysis/h1/create one");
  command("/analysis/h1/create one title");
  command("/analysis/h1/create two \"a title of words\" 20 0 10 cm");
  command("/analysis/h1/create three \"with a function\" 5 1 1000 keV log10");
  command("/analysis/h1/create four \"with log bins\" 5 1 1000 keV none log");
  command("/analysis/h1/create five t 5 1 1000 keV sin");
  command("/analysis/h1/create six t many 1 1000");
  command("/analysis/h1/set 0 5 0 20 MeV");
  command("/analysis/h1/set 7 5 0 20 MeV");
  command("/analysis/h1/set -1 5 0 20 MeV");
  command("/analysis/h1/set 1 5 0");
  command("/analysis/h1/setX 1 5 0 20");
  command("/analysis/h1/setTitle 1 \"now this\"");
  command("/analysis/h1/setTitle 1 word");
  command("/analysis/h1/setTitle 2 \"\"");
  command("/analysis/h1/setXaxis 1 \"energy [MeV]\"");
  command("/analysis/h1/setYaxis 1 counts");
  command("/analysis/h1/setXaxisLog 1 true");
  command("/analysis/h1/setZaxis 1 counts");
  command("/analysis/h1/setAscii 1");
  command("/analysis/h1/setAscii 2 0");
  command("/analysis/h1/setActivation 0 false");
  command("/analysis/h1/list");
  command("/analysis/h2/create plane \"a plane\" 5 0 10 cm none linear 6 0 20 mm none linear");
  command("/analysis/h2/create small \"a plane\"");
  command("/analysis/h2/set 1 3 0 1 none none linear 4 1 10 none none log");
  command("/analysis/h2/setX 0 7 0 1 none none linear");
  command("/analysis/h2/setY 0 8 0 1 none none linear");
  command("/analysis/h2/setX 0 7 0 1");
  command("/analysis/h2/setY 1 8 0 1");
  command("/analysis/h2/setZ 1 8 0 1");
  command("/analysis/h2/setZaxis 1 depth");
  command("/analysis/h3/create box t 2 0 1 none none linear 2 0 1 none none linear 2 0 1");
  command("/analysis/h3/setX 0 2 0 1");
  command("/analysis/h3/setY 0 2 0 1");
  command("/analysis/h3/setZ 0 2 0 1");
  command("/analysis/p1/create prof \"a profile\" 5 0 1 cm none linear 0 3 MeV");
  command("/analysis/p1/create prof2 \"a profile\"");
  command("/analysis/p1/set 0 5 0 1 cm none linear 0 3 MeV log");
  command("/analysis/p1/setX 0 5 0 1");
  command("/analysis/p1/setY 0 0 1");
  command("/analysis/p2/create prof \"a profile\" 2 0 1 cm none linear 2 0 1 cm none linear 0 3 MeV");
  command("/analysis/p2/set 0 2 0 1 cm none linear 3 0 1 cm none linear 0 3");
  command("/analysis/h1/setActivationToAll true");
  command("/analysis/h1/setPlottingToAll false");
  command("/analysis/h1/setPlotting 0 false");
  command("/analysis/verbose 1");
  command("/analysis/verbose 5");
  command("/analysis/compression 3");
  command("/analysis/setActivation true");
  command("/analysis/setDefaultFileType pdf");
  command("/analysis/setDefaultFileType csv");
  command("/analysis/nothing");
  command("/analysis/setFileName m");
  command("/analysis/openFile");
  for (int n = 0; n < a->GetNofH1s(); ++n) {
    a->FillH1(n, 0.5 * cm);
    say("h1", a->GetH1Nbins(n));
    say("h1", a->GetH1Title(n));
  }
  a->FillH2(0, 1. * cm, 5. * mm);
  a->FillP1(0, 0.5 * cm, 1. * MeV);
  command("/analysis/write");
  command("/analysis/reset");
  command("/analysis/closeFile false");
  G4StateManager::GetStateManager()->SetNewState(G4State_Idle);
  a->CreateNtuple("t", "rows of it");
  a->CreateNtupleDColumn("x");
  a->FinishNtuple();
  command("/analysis/list");
  command("/analysis/list false");
  command("/analysis/h1/list false");
  command("/analysis/h2/list");
  command("/analysis/ntuple/setFileName 0 own.csv");
  command("/analysis/ntuple/setFileName 4 own.csv");
  command("/analysis/ntuple/setActivation 0 false");
  command("/analysis/ntuple/setActivation 0");
  command("/analysis/ntuple/setActivationToAll false");
  say("of the manager", a->GetActivation());
  command("/analysis/ntuple/setFileNameToAll all");
  say("of the manager", a->GetFileName());
  command("/analysis/openFile n.csv");
  command("/analysis/ntuple/list");
  a->FillNtupleDColumn(0, 0.5);
  a->AddNtupleRow();
  command("/analysis/write");
  command("/analysis/closeFile");
  G4StateManager::GetStateManager()->SetNewState(G4State_GeomClosed);
  command("/analysis/write");
  command("/analysis/list");
  command("/analysis/h1/list");
}

inline void names() {
  auto* a = G4AnalysisManager::Instance();
  std::filesystem::create_directory("histos");
  std::filesystem::create_directory("rows");
  a->SetDefaultFileType("csv");
  a->SetDefaultFileType("pdf");
  say("dir", a->SetHistoDirectoryName("histos"));
  say("dir", a->SetNtupleDirectoryName("rows"));
  a->CreateH1("a", "one", 2, 0., 1.);
  a->CreateH1("b", "own file", 2, 0., 1.);
  a->CreateH1("c", "the same file", 2, 0., 1.);
  a->CreateH1("d", "of an odd kind", 2, 0., 1.);
  a->SetH1FileName(1, "own.csv");
  a->SetH1FileName(2, "own.csv");
  a->SetH1FileName(3, "own.pdf");
  a->SetH1FileName(9, "own.csv");
  for (int n = 0; n < 4; ++n) {
    a->CreateNtuple("t" + std::to_string(n), "rows");
    a->CreateNtupleIColumn("n");
    a->FinishNtuple();
  }
  a->SetNtupleFileName(1, "mine");
  a->SetNtupleFileName(2, "mine.csv");
  a->SetNtupleFileName(3, "mine.odd");
  say("open", a->OpenFile("sub.name.csv"));
  say("late", a->SetHistoDirectoryName("rows"));
  for (int n = 0; n < 4; ++n) {
    a->FillH1(n, 0.25);
    a->FillNtupleIColumn(n, 0, n);
    a->AddNtupleRow(n);
  }
  say("write", a->Write());
  say("write", a->Write());
  say("one", a->WriteH1(0, "one.csv"));
  say("one", a->WriteH1(9, "one.csv"));
  say("one", a->WriteH1(0, "one.pdf"));
  say("one", a->WriteH1(0, "nowhere/one.csv"));
  say("close", a->CloseFile());
}

inline void without_directory() {
  auto* a = G4AnalysisManager::Instance();
  a->SetHistoDirectoryName("missing");
  a->SetNtupleDirectoryName("missing");
  a->CreateH1("a", "one", 2, 0., 1.);
  a->CreateNtuple("t", "rows");
  a->CreateNtupleIColumn("n");
  a->FinishNtuple();
  say("dir", a->GetHistoDirectoryName());
  say("open", a->OpenFile("x.csv"));
  say("dir", a->GetHistoDirectoryName());
  a->FillNtupleIColumn(0, 1);
  a->AddNtupleRow();
  a->Write();
  a->CloseFile();
  say("into a directory that is not there", a->OpenFile("missing/x.csv"));
  a->FillH1(0, 0.5);
  say("write", a->Write());
  say("close", a->CloseFile());
}

inline void verbose() {
  auto* a = G4AnalysisManager::Instance();
  for (int level = 4; level >= 0; --level) {
    a->SetVerboseLevel(level);
    const G4String n = std::to_string(level);
    a->CreateH1("h" + n, "one", 2, 0., 1. * cm, "cm");
    a->CreateP2("p" + n, "one", 2, 0., 1., 2, 0., 1.);
    a->SetP2Ascii(4 - level, true);
    a->CreateNtuple("t" + n, "rows");
    a->CreateNtupleDColumn("x");
    a->CreateNtupleSColumn("s");
    a->FinishNtuple();
    a->SetH1(0, 3, 0., 1. * cm, "cm");
    a->SetH1FileName(0, "own" + n + ".csv");
    a->OpenFile("v" + n + ".csv");
    a->FillH1(0, 0.5 * cm);
    a->FillP2(0, 0.5, 0.25, 3., 0.5);
    a->FillNtupleDColumn(0, 0.5);
    a->FillNtupleSColumn(1, "word");
    a->AddNtupleRow();
    a->Write();
    a->Write();
    a->WriteH1(0, "extra" + n + ".csv");
    a->Reset();
    a->CloseFile();
  }
  a->SetVerboseLevel(4);
  a->Clear();
  a->SetVerboseLevel(-1);
}

inline void clear() {
  auto* a = G4AnalysisManager::Instance();
  for (int pass = 0; pass < 2; ++pass) {
    say("first", a->SetFirstHistoId(pass + 1));
    say("first", a->SetFirstNtupleId(1));
    say("id", a->CreateH1("a", "one", 2, 0., 1.));
    say("id", a->CreateH1("b", "two", 2, 0., 1.));
    say("id", a->CreateNtuple("t", "rows"));
    a->CreateNtupleDColumn("x");
    a->FinishNtuple();
    a->SetH1Activation(pass + 1, false);
    a->OpenFile("e.csv");
    a->FillH1(pass + 1, 0.5);
    a->FillNtupleDColumn(0, 0.5);
    a->AddNtupleRow();
    a->Write();
    a->CloseFile();
    a->List(false);
    a->Clear();
    say("count", a->GetNofH1s());
    say("count", a->GetNofNtuples());
    a->List(false);
  }
}

inline void no_name() {
  auto* a = G4AnalysisManager::Instance();
  a->CreateH1("a", "one", 2, 0., 1.);
  a->FillH1(0, 0.5);
  say("open", a->OpenFile());
  a->SetDefaultFileType("csv");
  say("write", a->Write());
  say("close", a->CloseFile());
  a->SetFileName("later");
  say("name", a->GetFileName());
  say("open", a->OpenFile());
  say("name", a->GetFileName());
  a->FillH1(0, 0.5);
  say("write", a->Write());
  say("close", a->CloseFile());
}
inline void no_type() {
  G4AnalysisManager::Instance()->CreateH1("a", "one", 2, 0., 1.);
  say("open", G4AnalysisManager::Instance()->OpenFile("x"));
}
inline void odd_type() { say("open", G4AnalysisManager::Instance()->OpenFile("x.pdf")); }

/// Without Write() a histogram is lost and an ntuple's rows are in their file, header and all, though nobody closed it.
inline void left_open() {
  auto* a = G4AnalysisManager::Instance();
  a->CreateH1("a", "one", 2, 0., 1.);
  a->CreateNtuple("t", "rows");
  a->CreateNtupleDColumn("x");
  a->FinishNtuple();
  a->OpenFile("o.csv");
  a->FillH1(0, 0.5);
  for (int n = 0; n < 2000; ++n) {
    a->FillNtupleDColumn(0, number(n % 7));
    a->AddNtupleRow();
  }
}
/// Closed without Write(): the ntuple's file counts as empty.
inline void not_written() {
  left_open();
  say("close", G4AnalysisManager::Instance()->CloseFile());
}

inline void csv_manager() {
  auto* a = G4CsvAnalysisManager::Instance();
  say("type", a->GetType());
  say("type", a->GetFileType());
  a->SetNtupleMerging(true);
  a->SetBasketSize(32000);
  a->SetVerboseLevel(1);
  a->CreateH1("a", "one", 2, 0., 1.);
  a->CreateNtuple("t", "rows");
  a->CreateNtupleDColumn("x");
  a->CreateNtupleIColumn("n");
  a->FinishNtuple();
  say("name", a->SetFileName("f.root"));
  say("name", a->GetFileName());
  say("open", a->OpenFile("f.root"));
  a->FillH1(0, 0.5);
  a->FillNtupleDColumn(0, 0.5);
  a->AddNtupleRow();
  for (int n = 0; n < 2; ++n) {
    a->SetIsCommentedHeader(false);
    a->SetIsHippoHeader(n == 1);
    a->CreateNtuple("header" + std::to_string(n), "another header");
    a->CreateNtupleDColumn("x");
    a->CreateNtupleIColumn("n");
    a->FinishNtuple();
    a->FillNtupleDColumn(n + 1, 0, 0.5);
    a->AddNtupleRow(n + 1);
  }
  a->Write();
  a->CloseFile();
  a->OpenFile("g");
  a->FillNtupleDColumn(1, 0, 0.5);
  a->AddNtupleRow(1);
  a->Write();
  a->CloseFile();
}

struct Case {
  const char* name;
  void (*run)();
};
inline const std::vector<Case>& cases() {
  static const std::vector<Case> c{{"files", files},           {"reading", reading},       {"getters", getters},         {"refused", refused}, {"odd_unit", odd_unit},
                                   {"cycles", cycles},         {"ntuples", ntuples},       {"activation", activation},   {"ascii", ascii},
                                   {"commands", commands},     {"names", names},           {"no_directory", without_directory}, {"verbose", verbose},
                                   {"clear", clear},           {"no_name", no_name},       {"no_type", no_type},         {"odd_type", odd_type},
                                   {"left_open", left_open},   {"not_written", not_written}, {"csv_manager", csv_manager}};
  return c;
}

/// Runs the case @p name in the directory it finds itself in.
inline int one(const char* name) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  static Words words;
  for (const Case& c : cases()) {
    if (std::string(c.name) != name) { continue; }
    c.run();
    return 0;
  }
  return 99;
}

/// All cases, each as "@ name", its lines, its exit code and its files. @param self this program, @param dir an empty directory
template <typename Line>
void all(const std::string& self, const std::filesystem::path& dir, const Line& line) {
  namespace fs = std::filesystem;
  const auto lines_of = [&line](const fs::path& p) {
    std::ifstream in(p);
    for (std::string l; std::getline(in, l);) { line(l); }
  };
  const fs::path here = fs::current_path();
  for (const Case& c : cases()) {
    const fs::path in = dir / c.name;
    fs::remove_all(in);
    fs::create_directories(in);
    fs::current_path(in);
    const int code = std::system(("\"\"" + self + "\" " + c.name + " >../" + c.name + ".txt 2>&1\"").c_str());
    fs::current_path(here);
    line(std::string("@ ") + c.name);
    lines_of(dir / (std::string(c.name) + ".txt"));
    line("exit " + std::to_string(code));
    std::vector<fs::path> made;
    for (const auto& f : fs::recursive_directory_iterator(in)) {
      if (f.is_regular_file()) { made.push_back(f.path()); }
    }
    std::sort(made.begin(), made.end());
    for (const fs::path& f : made) {
      line("file " + fs::relative(f, in).generic_string());
      lines_of(f);
    }
  }
}

}  // namespace analysis_cases
