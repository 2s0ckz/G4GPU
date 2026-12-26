// P52 (docs/RISK.md V1055): the settings of the RUNNING QBBC against the port's.
//
// ref/settings/settings.cc prints every process, model, data set and parameter of a QBBC that has been initialised,
// from its objects: 23,504 lines for 11.1.1 (ref/oracle/settings_11.1.1.txt). A default read in a header is not
// a setting: G4EmParameters' default fluctuation model is not the one G4EmStandardPhysics sets, and the port had the
// default's for its whole life (V929).
//
// Every row below asks the port the same question by calling the function or reading the constant the transport uses,
// and names the file and a piece of the line where that stands. The line number is looked up when the test runs, so
// it is never stale, and a place that is gone is a failure. What the port does not have is a GAP with the sentence
// that says what a run does about it.
//
// The whole table goes to out/settings_table.md; the screen gets what differs.
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "core/particle.cuh"
#include "core/track_buffer.cuh"
#include "data/materials.cuh"
#include "physics/decay/decay.cuh"
#include "physics/em/coulomb_scattering.cuh"
#include "physics/em/electron_processes.cuh"
#include "physics/em/em_lambda_table.cuh"
#include "physics/em/hadron_lambda.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/em/lepton_lambda.cuh"
#include "physics/em/muon_radiative.cuh"
#include "physics/em/pair_production.cuh"
#include "physics/em/urban_msc.cuh"
#include "physics/em/wentzel_msc.cuh"
#include "physics/hadronic/deexcitation/deex_params.cuh"
#include "physics/hadronic/deexcitation/excitation_handler.cuh"
#include "physics/hadronic/elastic_wiring.cuh"
#include "physics/hadronic/emextra/config.cuh"
#include "physics/hadronic/emextra_wiring.cuh"
#include "physics/hadronic/inelastic_wiring.cuh"
#include "physics/hadronic/interaction_queue.cuh"
#include "physics/hadronic/neutron_general_xs.cuh"

using namespace g4gpu;
using R = double;
using PT = ParticleType;
namespace ex = g4gpu::physics::hadronic::emextra;

static std::map<std::string, std::string> g4;  ///< "where\tname" -> value, the first of a repeated name
static std::map<std::string, std::set<std::string>> processes;
static int rows = 0, equal = 0, differ = 0, gaps = 0, nowhere = 0;
static std::FILE* table = nullptr;

// The files the rows point at.
static const char* const kUrban = "physics/em/urban_msc.cuh";
static const char* const kWentzel = "physics/em/wentzel_msc.cuh";
static const char* const kRange = "physics/em/hadron_range.cuh";
static const char* const kStepper = "physics/stepper.cuh";
static const char* const kElectron = "physics/em/electron_processes.cuh";
static const char* const kCoulomb = "physics/em/coulomb_scattering.cuh";
static const char* const kMuRad = "physics/em/muon_radiative.cuh";
static const char* const kPart = "core/particle.cuh";
static const char* const kFluct = "physics/em/fluctuation.cuh";
static const char* const kLamTab = "physics/em/em_lambda_table.cuh";
static const char* const kInel = "physics/hadronic/inelastic_wiring.cuh";
static const char* const kElas = "physics/hadronic/elastic_wiring.cuh";
static const char* const kNeut = "physics/hadronic/neutron_general_xs.cuh";
static const char* const kUpload = "host/hadronic_upload.cuh";

static const std::vector<std::string>& source(const char* file) {
  static std::map<std::string, std::vector<std::string>> cache;
  auto& lines = cache[file];
  if (lines.empty()) {
    std::ifstream f(std::string("src/") + file);
    for (std::string l; std::getline(f, l);) { lines.push_back(l); }
  }
  return lines;
}
static int line_of(const char* file, const char* text) {
  const auto& lines = source(file);
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (lines[i].find(text) != std::string::npos) { return static_cast<int>(i) + 1; }
  }
  return 0;
}
static std::string place(const char* file, const char* text) {
  const int l = line_of(file, text);
  if (l == 0) {
    ++nowhere;
    std::printf("FAIL no line of src/%s holds \"%s\"\n", file, text);
  }
  return std::string(file) + ":" + std::to_string(l);
}

/// How the port's side of a row is known: a word written in this file, a constant of the port, or a call of its code.
static int kinds[3] = {0, 0, 0};
static int kind_of(const char* arg) {
  const std::string s = arg;
  if ((s[0] == '"' && s.find('+') == std::string::npos) || s == "true" || s == "false" || std::isdigit(static_cast<unsigned char>(s[0])) || s.rfind("s.", 0) == 0) { return 0; }
  const auto open = s.find('(');
  if (open == std::string::npos || s.rfind("double(", 0) == 0 && s.find('(', open + 1) == std::string::npos) { return 1; }
  return 2;
}
static std::string num(double v) {
  char b[40];
  std::snprintf(b, sizeof b, "%.10g", v);
  return b;
}

static int last_kind = 0;
static void rowv(const std::string& where, const std::string& name, const std::string& port, const char* file, const char* text) {
  const auto it = g4.find(where + "\t" + name);
  const std::string have = it == g4.end() ? "(not printed)" : it->second;
  bool same = have == port;
  if (!same && it != g4.end()) {
    char *e1 = nullptr, *e2 = nullptr;
    const double a = std::strtod(have.c_str(), &e1), b = std::strtod(port.c_str(), &e2);
    same = e1 != have.c_str() && *e1 == 0 && e2 != port.c_str() && *e2 == 0 && std::fabs(a - b) <= 2e-9 * std::fabs(a);
  }
  const std::string at = place(file, text);
  // A class name that no function of the port gave is a word written here, whatever variable brought it.
  if (last_kind == 1 && port.rfind("G4", 0) == 0) { last_kind = 0; }
  ++rows;
  ++kinds[last_kind];
  if (same) {
    ++equal;
  } else {
    ++differ;
    std::printf("FAIL %s, %s: Geant4 %s, port %s (%s)\n", where.c_str(), name.c_str(), have.c_str(), port.c_str(), at.c_str());
  }
  std::fprintf(table, "| %s | %s | %s | %s | %s | %s | %s |\n", where.c_str(), name.c_str(), have.c_str(), port.c_str(), at.c_str(),
               last_kind == 0 ? "written" : last_kind == 1 ? "constant" : "call",
               same ? "equal" : "**DIFFERENT**");
}
static void row(const std::string& w, const std::string& n, const std::string& p, const char* f, const char* t) { rowv(w, n, p, f, t); }
static void row(const std::string& w, const std::string& n, const char* p, const char* f, const char* t) { rowv(w, n, p, f, t); }
static void row(const std::string& w, const std::string& n, double p, const char* f, const char* t) { rowv(w, n, num(p), f, t); }
static void row(const std::string& w, const std::string& n, bool p, const char* f, const char* t) { rowv(w, n, p ? "true" : "false", f, t); }

#define row(w, n, p, f, t) (last_kind = kind_of(#p), row(w, n, p, f, t))

static void gap(const std::string& where, const std::string& what, const char* run, const char* file, const char* text) {
  ++gaps;
  std::fprintf(table, "| %s | %s | registered | not transported | %s | - | GAP: %s |\n", where.c_str(), what.c_str(),
               place(file, text).c_str(), run);
}

/// `ionisation_fluctuates_as_ion` came with P61 (V929); before it a muon's low-energy model answered as its other one.
template <typename T>
static auto as_ion(T t, double e, int) -> decltype(ionisation_fluctuates_as_ion(t, e)) { return ionisation_fluctuates_as_ion(t, e); }
template <typename T>
static bool as_ion(T t, double, long) { return uses_ion_fluctuations(t); }
static const char* fluct_class() { return line_of(kFluct, "real_t fluc_ionisation(") ? "G4UrbanFluctuation" : "G4UniversalFluctuation"; }

static const char* model_class(em::HadronIoniModel m) {
  switch (m) {
    case em::HadronIoniModel::kBragg: return "G4BraggModel";
    case em::HadronIoniModel::kBraggIon: return "G4BraggIonModel";
    case em::HadronIoniModel::kICRU73QO: return "G4ICRU73QOModel";
    case em::HadronIoniModel::kBetheBloch: return "G4BetheBlochModel";
    default: return "G4MuBetheBlochModel";
  }
}

struct HadModel { const char* cls; double lo, hi; };

static void hadronic_process(const std::string& where, const char* process, PT t, const char* xs, const std::vector<HadModel>& models,
                     const char* file, const char* text) {
  row(where, "class", process, file, text);
  row(where, "useIntegralXS", true, kInel, "inline hp::HadXsType hadronic_shape_of");
  row(where, "aScaleFactor", 1.0, file, text);
  row(where + "/data set 0", "class", xs, file, text);
  if (g4.count(where + "/data set 1\tclass")) { row(where + "/data set 1", "class", "none", file, text); }
  const bool em_projectile = t == PT::kGamma || t == PT::kElectron || t == PT::kPositron || is_muon(t);
  if (em_projectile) { row(where, "fXSType", "enum 0", file, text); }
  if (t != PT::kNeutron && !em_projectile) {
    // The enumerations have one order: 0 none, 1 increasing, 2 decreasing, 3 one peak, 4 two peaks.
    row(where, "fXSType", "enum " + std::to_string(static_cast<int>(had::hadronic_shape_of(t))), kInel, "inline hp::HadXsType hadronic_shape_of");
    row(where, "minKinEnergy", em::kHadIntegralMinEnergy<R>(), "physics/em/hadron_lambda.cuh", "kHadIntegralMinEnergy()");
  }
  for (std::size_t i = 0; i <= models.size(); ++i) {
    const std::string w = where + "/model " + std::to_string(i);
    if (i == models.size()) {
      if (g4.count(w + "\tclass")) { row(w, "class", "none", file, text); }
      break;
    }
    row(w, "class", models[i].cls, file, text);
    row(w, "theMinEnergy", models[i].lo, file, text);
    row(w, "theMaxEnergy", models[i].hi, file, text);
    row(w, "isBlocked", false, file, text);
    row(w, "recoilEnergyThreshold", 0.0, file, text);
  }
}

/// msc: process, models, and the table of the transport mean free path.
static void scattering(PT t, bool lepton) {
  const std::string w = std::string(particle_name(t)) + "/msc";
  row(w, "class", lepton ? "G4eMultipleScattering" : is_muon(t) ? "G4MuMultipleScattering" : "G4hMultipleScattering", kStepper, lepton ? "inline bool step_lepton(" : "inline bool step_hadron(");
  row(w, "stepLimit", lepton ? "enum 1" : "enum 0", kUrban, lepton ? "kFacSafety()" : "kTlimitMinMinimal()");
  row(w, "geomMin", em::kGeomMin<R>(), kUrban, "kGeomMin()");
  row(w, "latDisplacement", lepton || em::kHadronLateralDisplacement<R>(), lepton ? kStepper : kRange, lepton ? "const bool lat_disp" : "kHadronLateralDisplacement()");
  for (int k = 0; k < (lepton ? 2 : 1); ++k) {
    const std::string m = w + "/model " + std::to_string(k);
    const bool wv = lepton ? k == 1 : uses_wentzel_msc(t);
    row(m, "class", wv ? "G4WentzelVIModel" : "G4UrbanMscModel", lepton ? kStepper : kPart, lepton ? "wv_msc" : "inline bool uses_wentzel_msc");
    row(m, "facrange", lepton ? em::kFacRange<R>() : em::kHadronFacRange<R>(), lepton ? kUrban : kRange, lepton ? "kFacRange()" : "kHadronFacRange()");
    if (lepton) {
      row(m, k ? "lowLimit" : "highLimit", em::kMscEnergyLimit<R>(), kCoulomb, "real_t kMscEnergyLimit()");
      row(m, "facsafety", em::kFacSafety<R>(), kUrban, "kFacSafety()");
    }
    if (wv) {
      row(m, "ssFactor", em::kWvSsFactor<R>(), kWentzel, "kWvSsFactor()");
      row(m, "tlimitminfix", em::kWvTlimitMinFix<R>(), kWentzel, "kWvTlimitMinFix()");
      row(m, "cosThetaMax", -1.0, kStepper, "kCosThetaLim = real_t(-1)");
      row(m, "useSecondMoment", false, kWentzel, "wv_sample_scattering(");
    } else {
      row(m, "masslimite", em::kMassLimite<R>(), kUrban, "real_t kMassLimite()");
      row(m, "dtrl", em::kDtrl<R>(), kUrban, "kDtrl()");
      row(m, "taulim", em::kTauLim<R>(), kUrban, "kTauLim()");
      row(m, "tlow", em::kTlow<R>(), kUrban, "kTlow()");
      row(m, "tlimitminfix", em::kTlimitMinFix<R>(), kUrban, "kTlimitMinFix()");
      row(m, "tlimitminfix2", em::kTlimitMinFix2<R>(), kUrban, "kTlimitMinFix2()");
      if (lepton) { row(m, "lambdalimit", em::kLambdaLimit<R>(), kUrban, "kLambdaLimit()"); }
    }
    // G4VMscModel builds a table below 1 GeV of mass; above, the model itself is asked.
    if (!wv && !lepton) {
      row(m, "transport mfp table", "null", kUrban, "inline real_t urban_lambda(");
    } else if (lepton && k == 1) {
      row(m, "transport mfp table", std::to_string(em::kWvLeptonBins) + " nodes " + num(em::kWvLeptonEMin) + " to 1e+08 type 2 spline", kWentzel, "int kWvLeptonBins");
    } else if (lepton) {
      const bool nodes = line_of(kUrban, "kMscBins = 43;") != 0;
      row(m, "transport mfp table", nodes ? "43 nodes 0.0001 to 100 type 2 spline" : "240 points, log-log", kUrban, "int kMscBins");
    } else {
      const bool own = line_of(kWentzel, "constexpr int kWvHadronBins = 85;") != 0;
      row(m, "transport mfp table", own ? "85 nodes 0.0001 to 1e+08 type 2 spline" : "none: the model, with the production cut in place of 0", kWentzel, own ? "int kWvHadronBins" : "still calls `wentzel_lambda` directly");
    }
  }
}

static void ionisation(PT t, bool lepton, std::set<std::string>& want) {
  const bool ion = uses_ion_ionisation(t);
  const std::string io = lepton ? "eIoni" : is_muon(t) ? "muIoni" : ion ? "ionIoni" : "hIoni";
  want.insert(io);
  const std::string i = std::string(particle_name(t)) + "/" + io;
  row(i, "class", lepton ? "G4eIonisation" : is_muon(t) ? "G4MuIonisation" : ion ? "G4ionIonisation" : "G4hIonisation", kPart,
      ion ? "inline bool uses_ion_ionisation" : is_muon(t) ? "inline bool is_muon" : "inline bool is_heavy_charged");
  if (lepton) {
    row(i + "/model 0", "class", "G4MollerBhabhaModel", kElectron, "inline real_t collision_dedx(");
    row(i + "/model 0", "fluctuation model", fluct_class(), kFluct, "sample_fluctuation(");
  } else {
    const ParticleDef<R> pd = particle_def<R>(t);
    const PT base = hadron_base_particle(t);
    row(i, "base particle", base == t ? "none" : particle_name(base), kPart, "ParticleType hadron_base_particle(");
    const double boundary = em::ioni_model_boundary<R>(t, pd);
    for (int k = 0; k < 2; ++k) {
      const std::string m = i + "/model " + std::to_string(k);
      const double e = boundary * (k ? 2 : 0.5);
      row(m, "class", model_class(em::hadron_ioni_model<R>(t, pd, e)), kRange, "inline HadronIoniModel hadron_ioni_model(");
      row(m, "fluctuation model", as_ion(t, e, 0) ? "G4IonFluctuations" : fluct_class(), kFluct, "sample_fluctuation(");
    }
    row(i + "/model 1", "lowLimit", boundary, kRange, "inline real_t ioni_model_boundary(");
  }
  row(i, "fXSType", "enum 3", lepton ? "physics/em/lepton_lambda.cuh" : "physics/em/hadron_lambda.cuh", "kOnePeak");
  row(i, "linLossLimit", ion ? 0.02 : lepton ? em::kLinearLossLimit<R>() : 0.01, lepton ? kElectron : kRange,
      lepton ? "real_t kLinearLossLimit()" : ion ? "t.loss_limit_ion = real_t(fine ? 1e-6 : 0.02);" : "t.loss_limit = real_t(fine ? 1e-6 : 0.01);");
  row(i, "dRoverRange", lepton ? em::kDRoverRange<R>() : em::kHadronDRoverRange<R>(), lepton ? kUrban : kRange, lepton ? "kDRoverRange()" : "real_t kHadronDRoverRange()");
  row(i, "finalRange", lepton ? em::kFinalRange<R>() : em::kHadronFinalRange<R>(), lepton ? kUrban : kRange, lepton ? "kFinalRange()" : "real_t kHadronFinalRange()");
  row(i, "lowestKinEnergy", lepton ? em::kElectronTrackingCut<R>() : em::kHadronTrackingCut<R>(), lepton ? kElectron : kRange,
      lepton ? "real_t kElectronTrackingCut()" : "real_t kHadronTrackingCut()");
  row(i, "lambdaFactor", em::kLambdaFactor<R>(), "physics/em/lepton_lambda.cuh", "kLambdaFactor()");
  row(i, "rndmStepFlag", false, kUrban, "kDRoverRange()");
  row(i, "subcutProducer", "null", kStepper, "sub-cutoff secondary producer, which is null");
  if (lepton || hadron_base_particle(t) == t) {
    const bool spl = lepton || em::hadron_table_uses_spline(em::hadron_species_of<R>(t));
    row(i, "dE/dx table", std::to_string(lepton ? em::kRangeBins : em::kHadronRangeBins) + " nodes 0.0001 to 1e+08 type 2 " + (spl ? "spline" : "linear"),
        lepton ? kElectron : kRange, lepton ? "int kRangeBins" : "bool hadron_table_uses_spline(");
  }
}

static void photon() {
  const std::string g = "gamma/GammaGeneralProc";
  row(g, "minPEEnergy", 0.15, kUpload, "const double min_pe = 150 * em::kEmKeV");
  row(g, "minEEEnergy", em::gamma_general_min_ee<R>(), "physics/em/gamma_processes.cuh", "real_t gamma_general_min_ee()");
  row(g, "minMMEnergy", had::gamma_general_min_mm<R>(), kUpload, "had::gamma_general_min_mm<double>()");
  row(g, "nLowE", 40.0, kUpload, "min_ee, 40, false");
  row(g, "nHighE", double(had::kGammaGeneralZone2Bins), kUpload, "had::kGammaGeneralZone2Bins");
  const struct { em::GammaSubProcess p; const char *name, *model, *ang; } sub[] = {
      {em::GammaSubProcess::kCompton, "Compton", "G4KleinNishinaCompton", "null"},
      {em::GammaSubProcess::kConversion, "conversion", "G4PairProductionRelModel", "G4ModifiedTsai"},
      {em::GammaSubProcess::kPhotoelectric, "photoelectric", "G4LivermorePhotoElectricModel", "G4SauterGavrilaAngularDistribution"},
      {em::GammaSubProcess::kRayleigh, "Rayleigh", "G4LivermoreRayleighModel", "G4RayleighAngularGenerator"}};
  for (const auto& s : sub) {
    const auto c = em::em_process_lambda_config(s.p, units::electron_mass_c2<double>());
    const std::string w = g + "/" + s.name;
    const char* const cfg = "inline EmProcessLambdaConfig em_process_lambda_config(";
    row(w + "/model 0", "class", s.model, kLamTab, cfg);
    row(w + "/model 0", "angular generator", s.ang, kLamTab, cfg);
    if (s.p == em::GammaSubProcess::kConversion) { row(w + "/model 0", "fIsUseLPMCorrection", true, "physics/em/pair_production.cuh", "gEgLPMActivation"); }
    row(w, "minKinEnergyPrim", c.min_kin_prim == DBL_MAX ? std::string("DBL_MAX") : num(c.min_kin_prim), kLamTab, "double min_kin_prim");
    row(w, "buildLambdaTable", c.build_lambda, kLamTab, "bool build_lambda");
    row(w, "startFromNull", c.start_from_null, kLamTab, "bool start_from_null");
    row(w, "splineFlag", c.spline, kLamTab, "bool spline");
    row(w, "minKinEnergy", c.min_kin, kLamTab, "double min_kin =");
  }
}

static void species(PT t) {
  const std::string n = particle_name(t);
  const int pdg = pdg_code(t);
  std::set<std::string> want = {"Transportation"};
  const bool lepton = t == PT::kElectron || t == PT::kPositron;

  if (lepton || is_heavy_charged(t)) {
    want.insert("msc");
    scattering(t, lepton);
    ionisation(t, lepton, want);
  }
  if (lepton) {
    want.insert({"eBrem", "CoulombScat", t == PT::kElectron ? "electronNuclear" : "positronNuclear"});
    if (t == PT::kPositron) {
      want.insert("annihil");
      row("e+/annihil", "fXSType", "enum 2", "physics/em/lepton_lambda.cuh", "inline real_t annihilation_majorant(");
      row("e+/annihil", "buildLambdaTable", false, "physics/em/lepton_lambda.cuh", "inline real_t annihilation_majorant(");
      row("e+/annihil/model 0", "class", "G4eeToTwoGammaModel", "physics/em/annihilation.cuh", "sample_annihilation_in_flight(");
    }
    hadronic_process(n + (t == PT::kPositron ? "/positronNuclear" : "/electronNuclear"), t == PT::kPositron ? "G4PositronNuclearProcess" : "G4ElectronNuclearProcess", t, "G4ElectroNuclearCrossSection",
                     {{"G4ElectroVDNuclearModel", 0, ex::vd_max_energy_MeV()}}, "physics/hadronic/emextra/config.cuh", "vd_max_energy_MeV()");
    const std::string b = n + "/eBrem";
    row(b, "fXSType", "enum 4", "physics/em/lepton_lambda.cuh", "kTwoPeaks");
    row(b + "/model 0", "class", "G4SeltzerBergerModel", "data/brems_data.cuh", "kSeltzerBergerLimit()");
    row(b + "/model 0", "highLimit", data::kSeltzerBergerLimit<R>(), "data/brems_data.cuh", "kSeltzerBergerLimit()");
    row(b + "/model 1", "class", "G4eBremsstrahlungRelModel", "data/brems_data.cuh", "kSeltzerBergerLimit()");
  }
  if (is_muon(t)) {
    want.insert("muonNuclear");
    hadronic_process(n + "/muonNuclear", "G4MuonNuclearProcess", t, "G4KokoulinMuonNuclearXS", {{"G4MuonVDNuclearModel", 0, ex::vd_max_energy_MeV()}},
                     "physics/hadronic/emextra/config.cuh", "vd_max_energy_MeV()");
  }
  if (em::radiative_row(t) >= 0) {
    const std::string x = is_muon(t) ? "mu" : "h", c = is_muon(t) ? "Mu" : "h";
    want.insert({x + "Brems", x + "PairProd"});
    row(n + "/" + x + "Brems/model 0", "class", "G4" + c + "BremsstrahlungModel", kMuRad, is_muon(t) ? "inline real_t mu_brem_dxs(" : "inline real_t h_brem_dxs(");
    row(n + "/" + x + "PairProd/model 0", "class", "G4" + c + "PairProductionModel", kMuRad, "inline real_t mu_pair_dxs(");
    for (const std::string& p : {"/" + x + "Brems", "/" + x + "PairProd"}) {
      row(n + p + "/model 0", "angular generator", "G4ModifiedMephi", kMuRad, "inline real_t modified_mephi_cos_theta(");
      row(n + p, "fXSType", "enum 1", "physics/em/hadron_lambda.cuh", "makes them `fEmIncreasing`");
      row(n + p, "spline", em::loss_tables_choice() == em::LossTables::kRepaired, "physics/em/hadron_lambda.cuh", "const bool rad_spline =");
    }
  }
  if (lepton || em::hadron_coul_row(t) >= 0) {
    want.insert("CoulombScat");
    const std::string c = n + "/CoulombScat";
    row(c + "/model 0", "class", "G4eCoulombScatteringModel", kCoulomb, "CoulombFinalState<real_t> coulomb_sample_secondaries(");
    row(c + "/model 0", "cosThetaMax", -1.0, kStepper, "kCosThetaLim = real_t(-1)");
    row(c + "/model 0", "recoilThreshold", 0.0, kCoulomb, "CoulombFinalState<real_t> coulomb_sample_secondaries(");
    row(c, "minKinEnergy", lepton ? em::kMscEnergyLimit<R>() : em::kCoulombHadronMinEnergy<R>(), kCoulomb,
        lepton ? "real_t kMscEnergyLimit()" : "real_t kCoulombHadronMinEnergy()");
  }

  if (decay::decay_table_for(pdg).count > 0) { want.insert("Decay"); }
  // G4Decay is registered for them too - a lifetime is written in G4Triton.cc - and does nothing: GetPDGStable is
  // true, so DecayIt returns at once and the mean life is 1e24 s.
  if ((t == PT::kTriton || t == PT::kAntiTriton) && g4[n + "\tGetPDGStable()"] == "true") { want.insert("Decay"); }
  if (had::has_at_rest_arm(t)) {
    const bool mu = t == PT::kMuonMinus;
    const bool bertini = decay::decay_at_rest_competitor(pdg) == decay::AtRestCompetitor::kHadronicAbsorptionBertini;
    const std::string s = mu ? "muMinusCaptureAtRest" : bertini ? "hBertiniCaptureAtRest" : "hFritiofCaptureAtRest";
    want.insert(s);
    row(n + "/" + s + "/model 0", "class", mu || bertini ? "G4CascadeInterface" : "G4TheoFSGenerator", "physics/hadronic/interaction_queue.cuh", "inline InteractionBucket at_rest_bucket(");
  }

  // ---------------------------------------------------------------------------------------------------- hadronic
  using E = had::ElasticChannel;
  const E ec = had::elastic_channel(t);
  const double top = had::hadronic_max_energy<R>();
  if (ec != E::kNone) {
    const std::string p = t == PT::kGenericIon ? "ionElastic" : "hadElastic";
    want.insert(p);
    const char* xs = ec == E::kChipsNucleon ? "G4BGGNucleonElasticXS" : ec == E::kHePion ? "G4BGGPionElasticXS" : "G4CrossSectionElastic";
    std::vector<HadModel> ms = {{ec == E::kChipsNucleon ? "G4ChipsElasticModel" : ec == E::kHePion ? "G4ElasticHadrNucleusHE" : ec == E::kIonDiffuse ? "G4NuclNuclDiffuseElastic" : "G4HadronElastic", 0, top}};
    if (ec == E::kAntiNucleus) { ms = {{"G4HadronElastic", 0, 100.1}, {"G4AntiNuclElastic", 100, top}}; }
    hadronic_process(n + "/" + p, "G4HadronElasticProcess", t, xs, ms, kElas, ec == E::kAntiNucleus ? "mr[0].max_energy = real_t(100.1)" : "inline ElasticChannel elastic_channel(");
    const char* nm = ec == E::kGheishaKaon ? "Glauber-Gribov" : ec == E::kAntiNucleus ? "AntiAGlauber" : ec == E::kGheishaLightIon || ec == E::kIonDiffuse ? "Glauber-Gribov Nucl-nucl" : nullptr;
    if (nm) { row(n + "/" + p + "/data set 0", "name", nm, kElas, "inline ElasticChannel elastic_channel("); }
  }
  using I = had::InelasticChannel;
  const I ic = had::inelastic_channel(t);
  const bool neutron = t == PT::kNeutron;
  if (ic != I::kNone) {
    const std::string own = t == PT::kDeuteron ? "d" : t == PT::kTriton ? "t" : t == PT::kGenericIon ? "ion" : n;
    const std::string p = neutron ? "NeutronGeneralProc/inelastic" : own + "Inelastic";
    if (!neutron) { want.insert(p); }
    const char* xs = ic == I::kParticleInelastic ? "G4ParticleInelasticXS" : ic == I::kNeutronInelastic ? "G4NeutronInelasticXS"
                     : ic == I::kBggPion ? "G4BGGPionInelasticXS" : "G4CrossSectionInelastic";
    std::vector<HadModel> ms;
    const auto L = had::inelastic_models<R>(t);
    for (int k = 0; k < L.n; ++k) {
      const char* c = L.model[k] == had::InelasticModel::kFtfp ? "G4TheoFSGenerator" : L.model[k] == had::InelasticModel::kBertini ? "G4CascadeInterface"
                      : L.model[k] == had::InelasticModel::kBinary ? "G4BinaryCascade" : "G4BinaryLightIonReaction";
      ms.push_back({c, L.range[k].min_energy, L.range[k].max_energy});
    }
    hadronic_process(n + "/" + p, "G4HadronInelasticProcess", t, xs, ms, kInel, "inline InelasticModelList<real_t> inelastic_models(");
    const char* nm = ic == I::kGgHadronNucleus ? "Glauber-Gribov" : ic == I::kGgNuclNucl ? "Glauber-Gribov Nucl-nucl" : ic == I::kAntiNucleus ? "AntiAGlauber" : nullptr;
    if (nm) { row(n + "/" + p + "/data set 0", "name", nm, kInel, "inline InelasticChannel inelastic_channel("); }
  }
  if (neutron) {
    want.insert("NeutronGeneralProc");
    const std::string g = "neutron/NeutronGeneralProc";
    row(g, "fMinEnergy", had::kNeutronXsEMin<R>(), kNeut, "kNeutronXsEMin()");
    row(g, "fMiddleEnergy", had::kNeutronXsEMiddle<R>(), kNeut, "kNeutronXsEMiddle()");
    row(g, "fMaxEnergy", had::kNeutronXsEMax<R>(), kNeut, "kNeutronXsEMax()");
    row(g, "fTimeLimit", had::kNeutronTimeLimit<R>(), kNeut, "kNeutronTimeLimit()");
    row(g, "nLowE", double(had::kNeutronXsLowBins), kNeut, "kNeutronXsLowBins =");
    row(g, "nHighE", double(had::kNeutronXsHighBins), kNeut, "kNeutronXsHighBins =");
    const char* const nw = "physics/hadronic/neutron_wiring.cuh";
    hadronic_process(g + "/elastic", "G4HadronElasticProcess", t, "G4NeutronElasticXS", {{"G4ChipsElasticModel", 0, top}}, nw, "chips");
    hadronic_process(g + "/capture", "G4NeutronCaptureProcess", t, "G4NeutronCaptureXS", {{"G4NeutronRadCapture", 0, top}}, nw, "G4NeutronRadCapture");
  }
  if (t == PT::kGamma) {
    want.insert("GammaGeneralProc");
    photon();
    hadronic_process("gamma/GammaGeneralProc/nuclear", "G4HadronInelasticProcess", t, "G4GammaNuclearXS",
             {{"G4LowEGammaNuclearModel", 0, ex::gn_low_energy_limit_MeV()}, {"G4CascadeInterface", ex::gn_low_energy_limit_MeV() - 1, ex::transition_max_MeV()},
              {"G4TheoFSGenerator", ex::transition_min_MeV(), ex::max_energy_MeV()}}, "physics/hadronic/emextra/config.cuh", "gn_low_energy_limit_MeV()");
  }

  // ------------------------------------------------------------------------------ the list of processes, whole
  std::string a, b;
  for (const auto& s : want) { a += s + " "; }
  for (const auto& s : processes[n]) { b += s + " "; }
  g4[n + "\tprocesses"] = b;
  row(n, "processes", a, "core/track_buffer.cuh", "inline SpeciesDisposition species_disposition(");
}

static void parameters() {
  const std::string e = "G4EmParameters";
  row(e, "minKinEnergy", em::kEmParamMinKinEnergy, kLamTab, "kEmParamMinKinEnergy");
  row(e, "maxKinEnergy", em::kEmParamMaxKinEnergy, kLamTab, "kEmParamMaxKinEnergy");
  row(e, "nbinsPerDecade", double(em::kEmParamBinsPerDecade), kLamTab, "kEmParamBinsPerDecade");
  row(e, "lambdaFactor", em::kLambdaFactor<R>(), "physics/em/lepton_lambda.cuh", "kLambdaFactor()");
  row(e, "linLossLimit", em::kLinearLossLimit<R>(), kElectron, "real_t kLinearLossLimit()");
  row(e, "lowestElectronEnergy", em::kElectronTrackingCut<R>(), kElectron, "real_t kElectronTrackingCut()");
  row(e, "lowestMuHadEnergy", em::kHadronTrackingCut<R>(), kRange, "real_t kHadronTrackingCut()");
  row(e, "energyLimit", em::kMscEnergyLimit<R>(), kCoulomb, "real_t kMscEnergyLimit()");
  row(e, "rangeFactor", em::kFacRange<R>(), kUrban, "kFacRange()");
  row(e, "rangeFactorMuHad", em::kHadronFacRange<R>(), kRange, "kHadronFacRange()");
  row(e, "safetyFactor", em::kFacSafety<R>(), kUrban, "kFacSafety()");
  row(e, "lambdaLimit", em::kLambdaLimit<R>(), kUrban, "kLambdaLimit()");
  row(e, "dRoverRange", em::kDRoverRange<R>(), kUrban, "kDRoverRange()");
  row(e, "finalRange", em::kFinalRange<R>(), kUrban, "kFinalRange()");
  for (const char* s : {"MuHad", "LIons", "Ions"}) {
    row(e, std::string("dRoverRange") + s, em::kHadronDRoverRange<R>(), kRange, "real_t kHadronDRoverRange()");
    row(e, std::string("finalRange") + s, em::kHadronFinalRange<R>(), kRange, "real_t kHadronFinalRange()");
  }
  row(e, "muhadLateralDisplacement", em::kHadronLateralDisplacement<R>(), kRange, "kHadronLateralDisplacement()");
  row(e, "fFluct", line_of(kFluct, "real_t fluc_ionisation(") ? "enum 2" : "enum 0", kFluct, "sample_fluctuation(");
  // Switches the port has one side of: the running value must be that side.
  const struct { const char *name, *value, *file, *text; } fixed[] = {
      {"lossFluctuation", "true", kFluct, "sample_fluctuation("},
      {"flagLPM", "true", "physics/em/pair_production.cuh", "kLpmActivation()"},
      {"cutAsFinalRange", "false", kUrban, "kFinalRange()"},
      {"applyCuts", "false", kStepper, "inline bool step_lepton("},
      {"lateralDisplacement", "true", kStepper, "const bool lat_disp"},
      {"lateralDisplacementAlg96", "true", kUrban, "displacement"},
      {"useAngGeneratorForIonisation", "false", "physics/em/hadron_delta.cuh", "kMaxTries"},
      {"useMottCorrection", "false", "physics/em/wentzel_xs.cuh", "Mott corrections always added"},
      {"integral", "true", "physics/em/lepton_lambda.cuh", "inline real_t integral_energy("},
      {"birks", "false", kStepper, "edep = loss"},
      {"fICRU90", "false", "data/materials.cuh", "icru90"},
      {"gener", "true", "physics/em/gamma_processes.cuh", "bool general_process"},
      {"fPolarisation", "false", "physics/em/klein_nishina.cuh", "kMaxLoop"},
      {"fMuDataFromFile", "false", kMuRad, "struct MuPairSamplingTable"},
      {"fPEKShell", "true", "data/photoelectric_data.cuh", "kPeMaxShells"},
      {"fMscPosiCorr", "true", kUrban, "is_positron"},
      {"onIsolated", "false", "physics/em/pair_production.cuh", "kCoulombThreshold()"},
      {"fDNA", "false", kStepper, "inline bool step_lepton("},
      {"tripletConv", "0", "physics/em/pair_production.cuh", "kCoulombThreshold()"},
      {"bremsTh", "100000000", "data/brems_data.cuh", "kSeltzerBergerLimit()"},
      {"bremsMuHadTh", "100000000", kMuRad, "MaxKinEnergy"},
      {"maxNIELEnergy", "0", kPart, "inline bool uses_nuclear_stopping("},
      {"fTransportationWithMsc", "enum 0", kStepper, "inline bool step_lepton("},
      {"mscStepLimit", "enum 1", kUrban, "kFacSafety()"},
      {"mscStepLimitMuHad", "enum 0", kUrban, "kTlimitMinMinimal()"},
      {"factorForAngleLimit", "1", "physics/em/wentzel_xs.cuh", "real_t wentzel_factor_a2()"},
      {"factorScreen", "1", "physics/em/wentzel_xs.cuh", "constexpr real_t fct = real_t(1.0)"},
      {"thetaLimit", "3.141592654", kStepper, "kCosThetaLim = real_t(-1)"},
      {"nucFormfactor", "enum 1", "physics/em/wentzel_xs.cuh", "fExponentialNF"},
      {"emSaturation", "null", kStepper, "edep = loss"},
      {"fluo", "false", kStepper, "atomic de-excitation, which option0 has off"},
      {"auger", "false", kStepper, "atomic de-excitation, which option0 has off"},
      {"pixe", "false", kStepper, "atomic de-excitation, which option0 has off"}};
  for (const auto& s : fixed) { row(e, s.name, s.value, s.file, s.text); }

  const std::string h = "G4HadronicParameters";
  row(h, "fMaxEnergy", had::hadronic_max_energy<R>(), kInel, "real_t hadronic_max_energy()");
  row(h, "fMinEnergyTransitionFTF_Cascade", had::ftf_transition_min<R>(), kInel, "real_t ftf_transition_min()");
  row(h, "fMaxEnergyTransitionFTF_Cascade", had::ftf_transition_max<R>(), kInel, "real_t ftf_transition_max()");
  row(h, "fEnableIntegralInelasticXS", true, kInel, "inline hp::HadXsType hadronic_shape_of");
  row(h, "fEnableIntegralElasticXS", true, kInel, "inline hp::HadXsType hadronic_shape_of");
  row(h, "fNeutronGeneral", true, kNeut, "kNeutronXsLowBins =");
  row(h, "fEnableBC", true, kPart, "inline bool is_bc_hadron_pdg(");
  row(h, "fEnableHyperNuclei", false, kPart, "kNumTypes");
  row(h, "fApplyFactorXS", false, kInel, "inline InelasticChannel inelastic_channel(");
  row(h, "fEnableDiffDissociationForBGreater10", false, "physics/hadronic/ftf/ftf_parameters.cuh", "enable_diff_dissociation_for_b_greater_10 = false");

  // G4DeexPrecoParameters prints sentences and the program splits each into name and value.
  const auto& d = deex::deex_params();
  const std::string x = "G4DeexPrecoParameters";
  const char* const f = "physics/hadronic/deexcitation/deex_params.cuh";
  const struct { const char* start; std::string port; const char* text; } sentence[] = {
      {"Type of pre-compound inverse x-section", num(d.preco_type), "int preco_type"},
      {"Pre-compound model active", d.preco_dummy ? "0" : "1", "bool preco_dummy"},
      {"Pre-compound excitation low energy", num(d.preco_low_energy * 1000) + " keV", "double preco_low_energy"},
      {"Pre-compound excitation high energy", num(d.preco_high_energy) + " MeV", "double preco_high_energy"},
      {"Type of de-excitation inverse x-section", num(d.deex_type), "int deex_type"},
      {"Type of de-excitation factory", d.deex_channel_type == deex::kCombined ? "Evaporation+GEM" : "?", "DeexChannelType deex_channel_type"},
      {"Min excitation energy", num(d.min_excitation * 1e6) + " eV", "double min_excitation"},
      {"Min energy per nucleon for multifragmentation", num(d.min_ex_per_nucleon_for_mf / 1000) + " GeV", "double min_ex_per_nucleon_for_mf"},
      {"Limit excitation energy for Fermi BreakUp", num(d.fbu_energy_limit) + " MeV", "double fbu_energy_limit"},
      {"Level density (1/MeV)", num(d.level_density), "double level_density"},
      {"Use simple level density model", d.level_density_flag ? "1" : "0", "bool level_density_flag"},
      {"Use discrete excitation energy of the residual", d.discrete_excitation_flag ? "1" : "0", "bool discrete_excitation_flag"},
      {"Time limit for long lived isomeres", num(d.max_life_time) + " ns", "double max_life_time"},
      {"Isomer production flag", d.isomer_production ? "1" : "0", "bool isomer_production"},
      {"Internal e- conversion flag", d.internal_conversion ? "1" : "0", "bool internal_conversion"},
      {"Correlated gamma emission flag", d.correlated_gamma ? "1" : "0", "bool correlated_gamma"},
      {"Max 2J for sampling of angular correlations", num(d.two_j_max), "int two_j_max"},
      {"Number of de-excitation channels", num(deex::kNumDeexChannels), nullptr}};
  for (const auto& l : sentence) {
    row(x, l.start, l.port, l.text ? f : "physics/hadronic/deexcitation/excitation_handler.cuh", l.text ? l.text : "int kNumDeexChannels");
  }

  // The cuts of the materials the port carries, 0.7 mm. The port's are written with nine digits.
  static data::Material<R> mats[data::kNumMaterials];
  data::build_b1_materials<R>(mats);
  const char* const names[] = {"G4_AIR", "G4_WATER", "G4_A-150_TISSUE", "G4_BONE_COMPACT_ICRU"};
  for (int i = 0; i < data::kNumMaterials; ++i) {
    const auto it = g4.find(std::string("production cuts\t") + names[i] + " gamma e- e+ proton");
    const char* s = it == g4.end() ? "" : it->second.c_str();
    const double port[3] = {mats[i].cut_gamma, mats[i].cut_electron, mats[i].cut_positron};
    const char* const p[3] = {"gamma", "e-", "e+"};
    for (int k = 0; k < 3; ++k) {
      char* end = nullptr;
      const double c = std::strtod(s, &end);
      const char* const next = std::strchr(end, ')');
      s = next ? next + 1 : end;
      const std::string nm = std::string(names[i]) + " " + p[k];
      g4["production cuts\t" + nm] = num(c);
      row("production cuts", nm, port[k], "data/materials.cuh", "inline void build_b1_materials(");
    }
  }
}

/// The port with one choice of `em::LossTables` against the settings of the Geant4 it stands for.
static bool compare(em::LossTables choice, const char* path, const char* out) {
  em::loss_tables_choice() = choice;
  em::step_range_choice() = em::StepRange::k11_1_1;  // both recordings have 7 points per decade (V1245)
  g4.clear();
  processes.clear();
  rows = equal = differ = nowhere = gaps = 0;
  kinds[0] = kinds[1] = kinds[2] = 0;
  std::printf("== %s\n", path);
  std::ifstream f(path);
  if (!f) {
    std::printf("FAIL: %s is not there (ref/settings writes it)\n", path);
    return false;
  }
  int lines = 0;
  for (std::string l; std::getline(f, l);) {
    while (!l.empty() && (l.back() == '\r' || l.back() == '\n')) { l.pop_back(); }
    const auto a = l.find('\t');
    const auto b = a == std::string::npos ? a : l.find('\t', a + 1);
    if (b == std::string::npos) { continue; }
    ++lines;
    const std::string where = l.substr(0, a), name = l.substr(a + 1, b - a - 1);
    g4.emplace(where + "\t" + name, l.substr(b + 1));
    const auto s = where.find('/');
    if (name == "class" && s != std::string::npos && where.find('/', s + 1) == std::string::npos) {
      processes[where.substr(0, s)].insert(where.substr(s + 1));
    }
  }
  table = std::fopen(out, "w");
  if (table == nullptr) {
    std::printf("FAIL: %s cannot be written\n", out);
    return false;
  }
  std::fprintf(table, "| where | setting | running Geant4 | port | place in src/ | how | |\n|---|---|---|---|---|---|---|\n");
  parameters();
  std::set<std::string> known;
  for (int i = 0; i < static_cast<int>(PT::kNumTypes); ++i) {
    const PT t = static_cast<PT>(i);
    known.insert(particle_name(t));
    species(t);
  }
  // Every particle with more than Transportation and Decay that the port has no species for.
  std::string others;
  int no = 0;
  for (const auto& p : processes) {
    if (known.count(p.first)) { continue; }
    std::string has;
    for (const auto& s : p.second) { has += s + " "; }
    if (has == "Transportation " || has == "Decay Transportation ") { continue; }
    others += p.first + " ";
    ++no;
    // A tau or an anti-hypernucleus is no charm or bottom hadron (`is_bc_hadron_pdg`) and only finds no row.
    gap(p.first, has, p.first.rfind("tau", 0) != 0 && p.first.find("hyper") == std::string::npos ? "refused as a gun; made in a run it is booked by its name"
                                                       : "refused as a gun; made in a run it is counted among the products without a species",
        "physics/hadronic/wiring.cuh", "BY NAME: a charm or bottom hadron");
  }
  std::fclose(table);
  std::printf("%d settings read, %d compared: %d equal, %d different, %d gaps\n", lines, rows, equal, differ, gaps);
  std::printf("the port's side: %d written in the test, %d constants, %d calls\n", kinds[0], kinds[1], kinds[2]);
  std::printf("without a species in the port (%d): %s\n", no, others.c_str());
  const bool ok = differ == 0 && nowhere == 0 && lines > 20000 && rows > 1000;
  return ok;
}

int main() {
  const bool repaired =
      compare(em::LossTables::kRepaired, "ref/oracle/settings_11.1.1_repaired.txt", "out/settings_table.md");
  const bool plain = compare(em::LossTables::k11_1_1, "ref/oracle/settings_11.1.1.txt", "out/settings_table_11.1.1.md");
  std::printf("%s\n", repaired && plain ? "PASS" : "FAIL");
  return repaired && plain ? 0 : 1;
}
