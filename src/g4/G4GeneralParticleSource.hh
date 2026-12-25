// G4GeneralParticleSource and its commands under /gps/, as in 11.1.1: with the same engine it makes the same primaries (ref/primaries, tests/test_gps.cu; docs/RISK.md V1201).
//
// Refused by name: a polarisation, an excited ion, and /gps/ene/type Epn, with which 11.1.1 itself ends.
#pragma once
#include <functional>
#include <memory>
#include <vector>
#include "g4/G4SingleParticleSource.hh"
#include "g4/G4UIcmdWithoutParameter.hh"

class G4GeneralParticleSourceMessenger;

class G4GeneralParticleSource : public G4VPrimaryGenerator {
 public:
  inline G4GeneralParticleSource();
  inline ~G4GeneralParticleSource() override;
  G4GeneralParticleSource(const G4GeneralParticleSource&) = delete;
  G4GeneralParticleSource& operator=(const G4GeneralParticleSource&) = delete;

  void GeneratePrimaryVertex(G4Event* event) override {
    std::vector<Source>& all = Data().sources;
    if (all.empty()) { g4gpu::g4::Refuse("G4GeneralParticleSource without a source", "All were taken away: /gps/source/add gives one."); }
    if (Data().multiple_vertex) {
      for (std::size_t i = 0; i < all.size(); ++i) { Take(static_cast<G4int>(i))->GeneratePrimaryVertex(event); }
      return;
    }
    if (all.size() > 1) {
      if (!Data().normalised) { Normalise(); }
      const G4double r = G4UniformRand();
      std::size_t i = 0;
      if (Data().flat) {
        i = static_cast<std::size_t>(static_cast<G4double>(all.size()) * r);
      } else {
        while (i + 1 < all.size() && r > Data().up_to[i]) { ++i; }
      }
      Take(static_cast<G4int>(i));
    }
    GetCurrentSource()->GeneratePrimaryVertex(event);
  }

  G4int GetNumberofSource() const { return static_cast<G4int>(Data().sources.size()); }
  void ListSource() const {
    G4cout << "The number of particle sources is: " << GetNumberofSource() << "\n Multiple Vertex sources: " << Data().multiple_vertex << G4endl;
    for (G4int i = 0; i < GetNumberofSource(); ++i) {
      const Source& s = Data().sources[i];
      const G4SingleParticleSource& one = *s.source;
      const auto* const d = one.GetParticleDefinition();
      G4cout << "\tsource " << i << " with intensity: " << s.intensity << "\n \t\tNum Particles: " << one.GetNumberOfParticles()
             << "; Particle type: " << d->GetParticleName() << "\n \t\tEnergy: " << G4BestUnit(one.GetParticleEnergy(), "Energy")
             << "\n \t\tPosition: " << G4BestUnit(one.GetPosDist()->GetCentreCoords(), "Length") << "\n \t\tAngular Distribution: " << one.GetAngDist()->GetDistType()
             << "\n \t\tEnergy Distribution: " << one.GetEneDist()->GetEnergyDisType() << "\n \t\tPosition Distribution Type: " << one.GetPosDist()->GetPosDisType()
             << "; Position Shape: " << one.GetPosDist()->GetPosDisShape() << G4endl;
    }
  }
  inline void SetCurrentSourceto(G4int i);
  void SetCurrentSourceIntensity(G4double v) {
    Data().sources.at(static_cast<std::size_t>(Data().current)).intensity = v;
    Data().normalised = false;
  }
  G4SingleParticleSource* GetCurrentSource() const { return Data().current < 0 ? nullptr : Data().sources[Data().current].source.get(); }
  G4int GetCurrentSourceIndex() const { return Data().current; }
  G4double GetCurrentSourceIntensity() const { return Data().current < 0 ? 0 : Data().sources[Data().current].intensity; }
  inline void ClearAll();
  inline void AddaSource(G4double intensity);
  inline void DeleteaSource(G4int i);
  void SetVerbosity(G4int) {}
  void SetMultipleVertex(G4bool b) { Data().multiple_vertex = b; }
  /// Every source as often as the others, and the intensity goes into the weight.
  /// In 11.1.1 the weights are made with the next source or intensity after this call and not by it: said last, it gives equal sources of weight 1. So it is here, with a word.
  void SetFlatSampling(G4bool b) {
    Data().flat = b;
    if (Data().normalised && GetNumberofSource() > 1) {
      G4cout << "/gps/source/flatsampling after the last source: the weights stay as they were, as in 11.1.1. Say it before /gps/source/add, or set an intensity after it." << G4endl;
    }
  }

  void SetParticleDefinition(G4ParticleDefinition* d) { GetCurrentSource()->SetParticleDefinition(d); }
  /// Of Geant4's base class, and without effect there too: the place is that of the source's G4SPSPosDistribution, which GetParticlePosition() gives.
  void SetParticlePosition(const G4ThreeVector&) {}
  G4ParticleDefinition* GetParticleDefinition() const { return GetCurrentSource()->GetParticleDefinition(); }
  void SetParticleCharge(G4double q) { GetCurrentSource()->SetParticleCharge(q); }
  void SetParticlePolarization(const G4ThreeVector& p) { GetCurrentSource()->SetParticlePolarization(p); }
  G4ThreeVector GetParticlePolarization() const { return G4ThreeVector(); }
  void SetParticleTime(G4double t) { GetCurrentSource()->SetParticleTime(t); }
  G4double GetParticleTime() const { return GetCurrentSource()->GetParticleTime(); }
  void SetNumberOfParticles(G4int n) { GetCurrentSource()->SetNumberOfParticles(n); }
  G4int GetNumberOfParticles() const { return GetCurrentSource()->GetNumberOfParticles(); }
  G4ThreeVector GetParticlePosition() const { return GetCurrentSource()->GetParticlePosition(); }
  G4ThreeVector GetParticleMomentumDirection() const { return GetCurrentSource()->GetParticleMomentumDirection(); }
  G4double GetParticleEnergy() const { return GetCurrentSource()->GetParticleEnergy(); }

 private:
  struct Source {
    std::unique_ptr<G4SingleParticleSource> source;
    G4double intensity;
  };
  /// The sources are those of the program, not of one object, as in 11.1.1, where each thread has a G4GeneralParticleSource of its own.
  struct All {
    std::vector<Source> sources;
    std::vector<G4double> up_to;  ///< the sum of the intensities up to each source, 1 at the last
    G4int current = 0;
    G4bool multiple_vertex = false, normalised = false, flat = false;
  };
  static All& Data() {
    static All* const a = [] {
      All* const made = new All;
      made->sources.push_back({std::make_unique<G4SingleParticleSource>(), 1.});
      return made;
    }();
    return *a;
  }
  static G4SingleParticleSource* Take(G4int i) {
    Data().current = i;
    return Data().sources[i].source.get();
  }
  static void Normalise() {
    G4double all = 0.;
    for (const Source& s : Data().sources) { all += s.intensity; }
    Data().up_to.clear();
    for (const Source& s : Data().sources) { Data().up_to.push_back(Data().up_to.empty() ? s.intensity / all : s.intensity / all + Data().up_to.back()); }
    for (Source& s : Data().sources) { s.source->GetBiasRndm()->SetIntensityWeight(Data().flat ? s.intensity / all * static_cast<G4double>(Data().sources.size()) : 1.); }
    Data().current = static_cast<G4int>(Data().sources.size()) - 1;  // 11.1.1 walks over them and stays at the last
    Data().normalised = true;
  }
  static G4GeneralParticleSourceMessenger*& Messenger() {
    static G4GeneralParticleSourceMessenger* m = nullptr;
    return m;
  }
};

/// The commands, each with what it does. The rules of their parameters are G4UIcommand's.
class G4GeneralParticleSourceMessenger : public G4UImessenger {
 public:
  explicit G4GeneralParticleSourceMessenger(G4GeneralParticleSource* gps) : gps_(gps) {
    using S = G4SingleParticleSource;
    using V = G4ThreeVector;
    Directory("/gps/", "The general particle source.");
    Directory("/gps/source/", "Several sources.");
    Directory("/gps/pos/", "Where the primaries start.");
    Directory("/gps/ang/", "Their directions.");
    Directory("/gps/ene/", "Their energies.");
    Directory("/gps/hist/", "Distributions given point by point.");

    Double("source/add", "addsource > 0.", [this](G4double v) { gps_->AddaSource(v); }, "addsource");
    Plain("source/list", [this] { gps_->ListSource(); });
    Plain("source/clear", [this] { gps_->ClearAll(); });
    Plain("source/show", [this] { G4cout << " Current source index:" << gps_->GetCurrentSourceIndex() << " ; Intensity:" << gps_->GetCurrentSourceIntensity() << G4endl; });
    Integer("source/set", "setsource >= 0", [this](G4int i) { gps_->SetCurrentSourceto(i); }, "setsource");
    Integer("source/delete", "deletesource > 0", [this](G4int i) { gps_->DeleteaSource(i); }, "deletesource");
    Double("source/intensity", "setintensity > 0.", [this](G4double v) { gps_->SetCurrentSourceIntensity(v); }, "setintensity");
    Bool("source/multiplevertex", false, [this](G4bool b) { gps_->SetMultipleVertex(b); });
    Bool("source/flatsampling", false, [this](G4bool b) { gps_->SetFlatSampling(b); });
    Plain("List", [] {
      auto* const t = G4ParticleTable::GetParticleTable();
      for (G4int i = 0; i < t->entries(); ++i) { G4cout << t->GetParticleName(i) << " "; }
      G4cout << G4endl;
    });

    G4String names;
    for (G4int i = 0; i < G4ParticleTable::GetParticleTable()->entries(); ++i) { names += G4ParticleTable::GetParticleTable()->GetParticleName(i) + " "; }
    auto* const particle = Word("particle", names + "ion", [this](const G4String& s) {
      ion_ = s == "ion";
      if (!ion_) { Gun()->SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(s)); }
    });
    particle->SetParameterName("particleName", true);
    particle->SetDefaultValue("geantino");
    Ion("ion", 'd', "0.0");
    Ion("ionLvl", 'i', "0");
    Vector("direction", "Px != 0 || Py != 0 || Pz != 0", [this](const V& v) {
      Gun()->GetAngDist()->SetAngDistType("planar");
      Gun()->GetAngDist()->SetParticleMomentumDirection(v);
    }, "P");
    Unit("energy", "GeV", [this](G4double v) {
      Gun()->GetEneDist()->SetEnergyDisType("Mono");
      Gun()->GetEneDist()->SetMonoEnergy(v);
    });
    Vector3("position", [this](const V& v) {
      Gun()->GetPosDist()->SetPosDisType("Point");
      Gun()->GetPosDist()->SetCentreCoords(v);
    });
    Unit("time", "ns", [this](G4double v) { Gun()->SetParticleTime(v); });
    Vector("polarization", "Px>=-1.&&Px<=1.&&Py>=-1.&&Py<=1.&&Pz>=-1.&&Pz<=1.", [this](const V& v) {
      if (v.mag2() != 0) { Fail("no process here reads a polarisation"); }
    }, "P");
    Integer("number", "N>0", [this](G4int n) { Gun()->SetNumberOfParticles(n); }, "N");
    Integer("verbose", "level>=0 && level <=2", [](G4int) {}, "level");

    using P = G4SPSPosDistribution;
    Word("pos/type", "Point Beam Plane Surface Volume", [this](const G4String& s) { Gun()->GetPosDist()->SetPosDisType(s); });
    Word("pos/shape", "Circle Annulus Ellipse Square Rectangle Sphere Ellipsoid Cylinder EllipticCylinder Para", [this](const G4String& s) { Gun()->GetPosDist()->SetPosDisShape(s); });
    Vector3("pos/centre", [this](const V& v) { Gun()->GetPosDist()->SetCentreCoords(v); });
    Vector("pos/rot1", "R1x != 0 || R1y != 0 || R1z != 0", [this](const V& v) { Gun()->GetPosDist()->SetPosRot1(v); }, "R1");
    Vector("pos/rot2", "R2x != 0 || R2y != 0 || R2z != 0", [this](const V& v) { Gun()->GetPosDist()->SetPosRot2(v); }, "R2");
    const struct { const char *name, *unit; void (P::*set)(G4double); } pos[] = {
        {"halfx", "cm", &P::SetHalfX}, {"halfy", "cm", &P::SetHalfY}, {"halfz", "cm", &P::SetHalfZ}, {"radius", "cm", &P::SetRadius}, {"inner_radius", "cm", &P::SetRadius0},
        {"sigma_r", "cm", &P::SetBeamSigmaInR}, {"sigma_x", "cm", &P::SetBeamSigmaInX}, {"sigma_y", "cm", &P::SetBeamSigmaInY}, {"paralp", "rad", &P::SetParAlpha},
        {"parthe", "rad", &P::SetParTheta}, {"parphi", "rad", &P::SetParPhi}};
    for (const auto& c : pos) { Unit(G4String("pos/") + c.name, c.unit, [this, set = c.set](G4double v) { (Gun()->GetPosDist()->*set)(v); }); }
    Word("pos/confine", "", [this](const G4String& s) { Gun()->GetPosDist()->ConfineSourceToVolume(s); });

    using A = G4SPSAngDistribution;
    Word("ang/type", "iso cos planar beam1d beam2d focused user", [this](const G4String& s) { Gun()->GetAngDist()->SetAngDistType(s); });
    Vector("ang/rot1", "AR1x != 0 || AR1y != 0 || AR1z != 0", [this](const V& v) { Gun()->GetAngDist()->DefineAngRefAxes("angref1", v); }, "AR1");
    Vector("ang/rot2", "AR2x != 0 || AR2y != 0 || AR2z != 0", [this](const V& v) { Gun()->GetAngDist()->DefineAngRefAxes("angref2", v); }, "AR2");
    const struct { const char* name; void (A::*set)(G4double); G4bool omittable; G4double without; } ang[] = {
        {"mintheta", &A::SetMinTheta, true, 0.}, {"maxtheta", &A::SetMaxTheta, true, pi}, {"minphi", &A::SetMinPhi, true, 0.}, {"maxphi", &A::SetMaxPhi, true, 2. * pi},
        {"sigma_r", &A::SetBeamSigmaInAngR, false, 0.}, {"sigma_x", &A::SetBeamSigmaInAngX, false, 0.}, {"sigma_y", &A::SetBeamSigmaInAngY, false, 0.}};
    for (const auto& c : ang) {
      auto* const cmd = Unit(G4String("ang/") + c.name, "", [this, set = c.set](G4double v) { (Gun()->GetAngDist()->*set)(v); }, c.omittable);
      if (c.omittable) { cmd->SetDefaultValue(c.without); }
      cmd->SetDefaultUnit("rad");
    }
    Vector3("ang/focuspoint", [this](const V& v) { Gun()->GetAngDist()->SetFocusPoint(v); });
    Bool("ang/user_coor", false, [this](G4bool b) { Gun()->GetAngDist()->SetUseUserAngAxis(b); });
    Bool("ang/surfnorm", false, [this](G4bool b) { Gun()->GetAngDist()->SetUserWRTSurface(b); });

    using E = G4SPSEneDistribution;
    Word("ene/type", "Mono Lin Pow Exp CPow Gauss Brem Bbody Cdg User Arb Epn LW", [this](const G4String& s) {
      G4SPSEneDistribution* const e = Gun()->GetEneDist();
      if (s == "Epn") { return Fail(G4String("refused. ") + G4SPSEneDistribution::kNoEpn); }
      // LW: evenly between the ends of the spectrum of /gps/hist, whose height is the weight.
      e->SetEnergyDisType(s == "LW" ? G4String("Lin") : s);
      if (s == "LW") {
        e->SetGradient(0.);
        e->SetInterCept(1.);
      }
      e->ApplyEnergyWeight(s == "LW");
    });
    const struct { const char* name; void (E::*set)(G4double); } ene[] = {{"min", &E::SetEmin}, {"max", &E::SetEmax}, {"mono", &E::SetMonoEnergy}, {"sigma", &E::SetBeamSigmaInE}};
    for (const auto& c : ene) { Unit(G4String("ene/") + c.name, "keV", [this, set = c.set](G4double v) { (Gun()->GetEneDist()->*set)(v); }); }
    const struct { const char* name; void (E::*set)(G4double); } bare[] = {
        {"alpha", &E::SetAlpha}, {"temp", &E::SetTemp}, {"ezero", &E::SetEzero}, {"gradient", &E::SetGradient}, {"intercept", &E::SetInterCept}};
    for (const auto& c : bare) { Double(G4String("ene/") + c.name, "", [this, set = c.set](G4double v) { (Gun()->GetEneDist()->*set)(v); }, "v"); }
    Double("ene/biasAlpha", "", [this](G4double v) { Gun()->GetEneDist()->SetBiasAlpha(v); }, "v");
    Plain("ene/calculate", [this] { Gun()->GetEneDist()->Calculate(); });
    Bool("ene/emspec", true, [this](G4bool b) { Gun()->GetEneDist()->InputEnergySpectra(b); });
    Bool("ene/diffspec", true, [this](G4bool b) { Gun()->GetEneDist()->InputDifferentialSpectra(b); });
    Bool("ene/applyEneWeight", true, [this](G4bool b) {
      if (Gun()->GetEneDist()->GetEnergyDisType() != "Lin") {
        Fail("Energy distribution is defined as " + Gun()->GetEneDist()->GetEnergyDisType() + ". /gps/ene/applyEneWeight is available only for Linear distribution.");
      } else { Gun()->GetEneDist()->ApplyEnergyWeight(b); }
    });

    const G4String kinds = "biasx biasy biasz biast biasp biase biaspt biaspp theta phi energy arb epn";
    Word("hist/type", kinds, [this](const G4String& s) { histogram_ = s; });
    Word("hist/reset", kinds, [this](const G4String& s) {
      if (s == "theta" || s == "phi") { Gun()->GetAngDist()->ReSetHist(s); }
      else if (s == "energy" || s == "arb") { Gun()->GetEneDist()->ReSetHist(s); }
      else if (s != "epn") { Gun()->GetBiasRndm()->ReSetHist(s); }
    });
    auto* const point = Vector("hist/point", "Ehi >= 0. && Weight >= 0.", [this](const V& v) {
      S* const g = Gun();
      if (histogram_ == "theta") { g->GetAngDist()->UserDefAngTheta(v); }
      else if (histogram_ == "phi") { g->GetAngDist()->UserDefAngPhi(v); }
      else if (histogram_ == "energy") { g->GetEneDist()->UserEnergyHisto(v); }
      else if (histogram_ == "arb") { g->GetEneDist()->ArbEnergyHisto(v); }
      else if (histogram_ == "epn") { Fail(G4String("refused. ") + G4SPSEneDistribution::kNoEpn); }
      else {
        static const struct { const char* name; void (G4SPSRandomGenerator::*set)(const G4ThreeVector&); } biases[] = {
            {"biasx", &G4SPSRandomGenerator::SetXBias}, {"biasy", &G4SPSRandomGenerator::SetYBias}, {"biasz", &G4SPSRandomGenerator::SetZBias},
            {"biast", &G4SPSRandomGenerator::SetThetaBias}, {"biasp", &G4SPSRandomGenerator::SetPhiBias}, {"biase", &G4SPSRandomGenerator::SetEnergyBias},
            {"biaspt", &G4SPSRandomGenerator::SetPosThetaBias}, {"biaspp", &G4SPSRandomGenerator::SetPosPhiBias}};
        for (const auto& b : biases) {
          if (histogram_ == b.name) { (g->GetBiasRndm()->*b.set)(v); }
        }
      }
    }, "");
    point->SetParameterName("Ehi", "Weight", "Junk", true, true);
    Word("hist/file", "", [this](const G4String& s) {
      histogram_ = "arb";
      Gun()->GetEneDist()->ArbEnergyHistoFile(s);
    });
    Word("hist/inter", "Lin Log Exp Spline", [this](const G4String& s) { Gun()->GetEneDist()->ArbInterpolate(s); });
  }

  void SetNewValue(G4UIcommand* c, G4String value) override {
    for (const Command& k : commands_) {
      if (k.first.get() != c) { continue; }
      now_ = c;
      k.second(value);
      return;
    }
  }
  /// What 11.1.1 answers. /gps/hist/point asks for it when it has two numbers: its third counts for nothing.
  G4String GetCurrentValue(G4UIcommand*) override { return "Not implemented yet"; }
  void SetParticleGun(G4SingleParticleSource* s) { gun_ = s; }
  G4SingleParticleSource* GetParticleGun() const { return gun_; }

 private:
  using Command = std::pair<std::unique_ptr<G4UIcommand>, std::function<void(const G4String&)>>;

  G4SingleParticleSource* Gun() {
    if (gun_ == nullptr) {
      G4Exception("G4GeneralParticleSourceMessenger::SetNewValue", "G4GPS003", FatalException,
                  ("Command " + now_->GetCommandPath() + " used but no particle sources are set. Add at least a source with: /gps/source/add.").c_str());
    }
    return gun_;
  }
  void Fail(const G4String& why) {
    G4ExceptionDescription ed;
    ed << now_->GetCommandPath() << ": " << why;
    now_->CommandFailed(ed);
  }

  template <typename C>
  C* Add(const G4String& name, std::function<void(const G4String&)> f) {
    C* const c = new C("/gps/" + name, this);
    commands_.emplace_back(std::unique_ptr<G4UIcommand>(c), std::move(f));
    return c;
  }
  void Directory(const char* path, const char* guidance) {
    auto d = std::make_unique<G4UIdirectory>(path);
    d->SetGuidance(guidance);
    directories_.push_back(std::move(d));
  }
  template <typename F>
  void Plain(const G4String& name, F f) { Add<G4UIcmdWithoutParameter>(name, [f](const G4String&) { f(); }); }
  template <typename F>
  void Double(const G4String& name, const char* range, F f, const char* parameter) {
    auto* const c = Add<G4UIcmdWithADouble>(name, [f](const G4String& s) { f(G4UIcmdWithADouble::GetNewDoubleValue(s)); });
    c->SetParameterName(parameter, false);
    if (range[0] != 0) { c->SetRange(range); }
  }
  template <typename F>
  void Integer(const G4String& name, const char* range, F f, const char* parameter) {
    auto* const c = Add<G4UIcmdWithAnInteger>(name, [f](const G4String& s) { f(G4UIcmdWithAnInteger::GetNewIntValue(s)); });
    c->SetParameterName(parameter, false);
    c->SetRange(range);
  }
  template <typename F>
  void Bool(const G4String& name, G4bool without, F f) {
    auto* const c = Add<G4UIcmdWithABool>(name, [f](const G4String& s) { f(G4UIcmdWithABool::GetNewBoolValue(s)); });
    c->SetParameterName("flag", true);
    c->SetDefaultValue(without);
  }
  template <typename F>
  G4UIcmdWithAString* Word(const G4String& name, const G4String& candidates, F f) {
    auto* const c = Add<G4UIcmdWithAString>(name, f);
    c->SetParameterName("name", false);
    if (!candidates.empty()) { c->SetCandidates(candidates); }
    return c;
  }
  template <typename F>
  G4UIcmdWithADoubleAndUnit* Unit(const G4String& name, const char* unit, F f, G4bool omittable = false) {
    auto* const c = Add<G4UIcmdWithADoubleAndUnit>(name, [f](const G4String& s) { f(G4UIcmdWithADoubleAndUnit::GetNewDoubleValue(s)); });
    c->SetParameterName("value", omittable);
    if (unit[0] != 0) { c->SetDefaultUnit(unit); }
    return c;
  }
  template <typename F>
  G4UIcmdWith3Vector* Vector(const G4String& name, const char* range, F f, const G4String& letter) {
    auto* const c = Add<G4UIcmdWith3Vector>(name, [f](const G4String& s) { f(G4UIcmdWith3Vector::GetNew3VectorValue(s)); });
    c->SetParameterName(letter + "x", letter + "y", letter + "z", false);
    c->SetRange(range);
    return c;
  }
  template <typename F>
  void Vector3(const G4String& name, F f) {
    auto* const c = Add<G4UIcmdWith3VectorAndUnit>(name, [f](const G4String& s) { f(G4UIcmdWith3VectorAndUnit::GetNew3VectorValue(s)); });
    c->SetParameterName("X", "Y", "Z", false);
    c->SetDefaultUnit("cm");
  }
  /// /gps/ion Z A [Q E] and /gps/ionLvl Z A [Q level]. The charge changes nothing, see G4ParticleGun::SetParticleCharge.
  void Ion(const char* name, char type, const char* without) {
    auto* const c = Add<G4UIcommand>(name, [this](const G4String& s) {
      if (!ion_) { return Fail("Set /gps/particle to ion before using this command"); }
      G4Tokenizer t(s);
      const G4int z = StoI(t()), a = StoI(t());
      t();
      const G4double excited = StoD(t());
      G4ParticleDefinition* const d = G4IonTable::GetIonTable()->GetIon(z, a, excited);
      if (d != nullptr) { return Gun()->SetParticleDefinition(d); }
      const char* const why = G4IonTable::RefusalReason(z, a, excited);
      Fail("Ion with Z=" + ItoS(z) + " A=" + ItoS(a) + (why != nullptr ? G4String(" is refused: ") + why : G4String(" is not defined")));
    });
    const struct { const char* n; char t; const char* v; } rest[] = {{"Z", 'i', "1"}, {"A", 'i', "1"}, {"Q", 'i', "0"}, {"E", type, without}};
    for (int i = 0; i < 4; ++i) {
      auto* const p = new G4UIparameter(rest[i].n, rest[i].t, i > 1);
      p->SetDefaultValue(rest[i].v);
      c->SetParameter(p);
    }
  }

  G4GeneralParticleSource* gps_;
  G4SingleParticleSource* gun_ = nullptr;
  G4UIcommand* now_ = nullptr;
  G4bool ion_ = false;
  G4String histogram_ = "biasx";
  std::vector<std::unique_ptr<G4UIdirectory>> directories_;
  std::vector<Command> commands_;
};

inline G4GeneralParticleSource::G4GeneralParticleSource() {
  if (Messenger() == nullptr) { Messenger() = new G4GeneralParticleSourceMessenger(this); }
  Messenger()->SetParticleGun(GetCurrentSource());
}
inline G4GeneralParticleSource::~G4GeneralParticleSource() {
  delete Messenger();
  Messenger() = nullptr;
}
inline void G4GeneralParticleSource::SetCurrentSourceto(G4int i) {
  if (i < 0 || i >= GetNumberofSource()) {
    G4ExceptionDescription why;
    why << "Trying to set source to index " << i << " but only " << GetNumberofSource() << " sources are defined.";
    G4Exception("G4GeneralParticleSource::SetCurrentSourceto", "G4GPS004", FatalException, why);
  }
  if (Messenger() != nullptr) { Messenger()->SetParticleGun(Take(i)); }
}
inline void G4GeneralParticleSource::ClearAll() {
  Data().sources.clear();
  Data().current = -1;
  Data().normalised = false;
  if (Messenger() != nullptr) { Messenger()->SetParticleGun(nullptr); }
}
inline void G4GeneralParticleSource::AddaSource(G4double intensity) {
  Data().sources.push_back({std::make_unique<G4SingleParticleSource>(), intensity});
  Normalise();
  if (Messenger() != nullptr) { Messenger()->SetParticleGun(GetCurrentSource()); }
}
/// The commands go to the first source if theirs is taken away. (11.1.1 leaves them with the one that is gone.)
inline void G4GeneralParticleSource::DeleteaSource(G4int i) {
  if (i < 0 || i >= GetNumberofSource()) {
    G4cout << " source index is invalid \n    it shall be < " << GetNumberofSource() << G4endl;
    return;
  }
  const G4bool of_the_commands = Messenger() != nullptr && Messenger()->GetParticleGun() == Data().sources[i].source.get();
  Data().sources.erase(Data().sources.begin() + i);
  Data().normalised = false;
  if (Data().current == i) { Data().current = Data().sources.empty() ? -1 : 0; } else if (Data().current > i) { --Data().current; }
  if (of_the_commands) { Messenger()->SetParticleGun(GetCurrentSource()); }
}
