// Every setting of the running physics list, one per line: `where <tab> name <tab> value` (P52, docs/RISK.md V1055).
//
// WHY. The port sampled energy loss with G4UniversalFluctuation for its whole life because its author read the default of
// G4EmParameters and not the constructor of the list, which sets fUrbanFluctuation. A setting is what the running
// program holds after initialisation, so it is read from there: the data members of the processes and models
// themselves, public or not, through a run of one event. Nothing here comes from a source file.
//
// A member a later Geant4 has renamed prints as "(no such member)" and does not stop the build, so the difference
// of two versions' outputs is the list of what to look at.
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>
#include <vector>

// Everything Geant4 includes from the standard library is above; from here on its members can be read.
#include "CLHEP/Units/PhysicalConstants.h"
#include "CLHEP/Units/SystemOfUnits.h"
#include "G4ThreeVector.hh"
#include "Randomize.hh"
#define private public
#define protected public
#include "G4Box.hh"
#include "G4CrossSectionDataStore.hh"
#include "G4DeexPrecoParameters.hh"
#include "G4EmElementSelector.hh"
#include "G4EmExtraParameters.hh"
#include "G4EmLowEParameters.hh"
#include "G4EmModelManager.hh"
#include "G4EmParameters.hh"
#include "G4GammaConversionToMuons.hh"
#include "G4GammaGeneralProcess.hh"
#include "G4HadronicInteraction.hh"
#include "G4HadronicParameters.hh"
#include "G4HadronicProcess.hh"
#include "G4LossTableManager.hh"
#include "G4Material.hh"
#include "G4NeutronGeneralProcess.hh"
#include "G4NistManager.hh"
#include "G4NuclearLevelData.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhysicsTable.hh"
#include "G4PhysicsVector.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4ProductionCutsTable.hh"
#include "G4RunManager.hh"
#include "G4Transportation.hh"
#include "G4UrbanMscModel.hh"
#include "G4PairProductionRelModel.hh"
#include "G4eBremsstrahlungRelModel.hh"
#include "G4VAtomDeexcitation.hh"
#include "G4VEmAngularDistribution.hh"
#include "G4VEmFluctuationModel.hh"
#include "G4VEmModel.hh"
#include "G4VEmProcess.hh"
#include "G4VEnergyLossProcess.hh"
#include "G4VMscModel.hh"
#include "G4VMultipleScattering.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4WentzelVIModel.hh"
#include "G4eCoulombScatteringModel.hh"
#include "repair2531.hh"
#undef private
#undef protected

namespace {

FILE* g_out = stdout;
std::string g_where;

void line(const std::string& name, const std::string& value) {
  std::fprintf(g_out, "%s\t%s\t%s\n", g_where.c_str(), name.c_str(), value.c_str());
}

template <typename T>
std::string text(const T& v) {
  using D = std::decay_t<T>;
  char b[64];
  if constexpr (std::is_same_v<D, bool>) {
    return v ? "true" : "false";
  } else if constexpr (std::is_enum_v<D>) {
    return "enum " + std::to_string(static_cast<long>(v));
  } else if constexpr (std::is_integral_v<D>) {
    return std::to_string(v);
  } else if constexpr (std::is_floating_point_v<D>) {
    if (v == DBL_MAX) { return "DBL_MAX"; }
    std::snprintf(b, sizeof b, "%.10g", static_cast<double>(v));
    return b;
  } else if constexpr (std::is_same_v<D, G4String> || std::is_same_v<D, std::string>) {
    return v;
  } else if constexpr (std::is_pointer_v<D>) {
    return v == nullptr ? "null" : "set";
  } else {
    return "?";
  }
}

template <typename F, typename O>
void field(F f, O& o, const char* name) {
  if constexpr (std::is_invocable_v<F, O&>) {
    line(name, text(f(o)));
  } else {
    line(name, "(no such member)");
  }
}
/// Whichever of two names of one member this Geant4 has.
template <typename A, typename B, typename O>
auto first_of(A a, B b, O& o) {
  if constexpr (std::is_invocable_v<A, O&>) { return a(o); } else { return b(o); }
}
/// Prints member or expression @p m of @p o, in Geant4's units: MeV, mm, ns.
#define SHOW(o, m) field([&](auto& x_) -> std::decay_t<decltype(x_.m)> { return x_.m; }, o, #m)

template <typename T>
std::string class_of(const T* p) {
  if (p == nullptr) { return "null"; }
  std::string s = typeid(*p).name();
  return s.rfind("class ", 0) == 0 ? s.substr(6) : s;
}

/// The nodes of a table: number, ends, whether splined; one line if every couple has the same.
void show_table(const char* name, const G4PhysicsTable* t) {
  if (t == nullptr) { line(name, "null"); return; }
  std::string all;
  for (std::size_t i = 0; i < t->size(); ++i) {
    const G4PhysicsVector* v = (*t)[i];
    std::ostringstream s;
    if (v == nullptr) {
      s << "none";
    } else {
      s << v->GetVectorLength() << " nodes " << v->Energy(0) << " to " << v->Energy(v->GetVectorLength() - 1)
        << " type " << static_cast<int>(v->GetType()) << (v->GetSpline() ? " spline" : " linear");
    }
    if (all.find(s.str()) == std::string::npos) { all += (all.empty() ? "" : "; ") + s.str(); }
  }
  line(name, all);
}

void show_model(G4VEmModel* m, const G4ParticleDefinition* p) {
  line("class", class_of(m));
  line("name", m->GetName());
  SHOW(*m, lowLimit); SHOW(*m, highLimit); SHOW(*m, eMinActive); SHOW(*m, eMaxActive);
  SHOW(*m, secondaryThreshold); SHOW(*m, polarAngleLimit);
  SHOW(*m, lossFlucFlag); SHOW(*m, theLPMflag); SHOW(*m, flagDeexcitation); SHOW(*m, flagForceBuildTable);
  SHOW(*m, useAngularGenerator); SHOW(*m, useBaseMaterials);
  line("fluctuation model", class_of(m->GetModelOfFluctuations()));
  line("angular generator", class_of(m->GetAngularDistribution()));
  line("triplet model", class_of(m->GetTripletModel()));
  int on = 0, bins = 0;
  double lo = 0, hi = 0;
  if (const auto* s = m->GetElementSelectors()) {
    for (const G4EmElementSelector* e : *s) {
      if (e == nullptr) { continue; }
      ++on;
      bins = e->nbins; lo = e->lowEnergy; hi = e->highEnergy;
    }
  }
  char b[128];
  std::snprintf(b, sizeof b, "%d couples, %d bins, %.10g to %.10g", on, bins, lo, hi);
  line("element selectors", on > 0 ? b : "off");
  if (auto* msc = dynamic_cast<G4VMscModel*>(m)) {
    SHOW(*msc, facrange); SHOW(*msc, facgeom); SHOW(*msc, facsafety); SHOW(*msc, skin); SHOW(*msc, dtrl);
    SHOW(*msc, lambdalimit); SHOW(*msc, geomMin); SHOW(*msc, geomMax); SHOW(*msc, steppingAlgorithm);
    SHOW(*msc, samplez); SHOW(*msc, latDisplasment); SHOW(*msc, useSpline);
    show_table("transport mfp table", m->xSectionTable);
  }
  if (auto* u = dynamic_cast<G4UrbanMscModel*>(m)) {
    SHOW(*u, masslimite); SHOW(*u, fr); SHOW(*u, taubig); SHOW(*u, tausmall); SHOW(*u, taulim);
    SHOW(*u, tlimitminfix); SHOW(*u, tlimitminfix2); SHOW(*u, geombig); SHOW(*u, geomlimit); SHOW(*u, smallstep);
    SHOW(*u, stepmin); SHOW(*u, drr); SHOW(*u, finalr); SHOW(*u, tlow); SHOW(*u, latDisplasmentbackup);
    SHOW(*u, dispAlg96); SHOW(*u, fPosiCorrection);
  }
  if (auto* w = dynamic_cast<G4WentzelVIModel*>(m)) {
    SHOW(*w, lowEnergyLimit); SHOW(*w, tlimitminfix); SHOW(*w, ssFactor); SHOW(*w, cosThetaMin);
    SHOW(*w, cosThetaMax); SHOW(*w, fixedCut); SHOW(*w, singleScatteringMode); SHOW(*w, isCombined);
    SHOW(*w, useSecondMoment);
  }
  if (auto* c = dynamic_cast<G4eCoulombScatteringModel*>(m)) {
    SHOW(*c, cosThetaMin); SHOW(*c, cosThetaMax); SHOW(*c, recoilThreshold); SHOW(*c, fixedCut); SHOW(*c, isCombined);
  }
  // Their own switches: `theLPMflag` above is G4VEmModel's and says nothing about the pair model.
  if (auto* r = dynamic_cast<G4PairProductionRelModel*>(m)) { SHOW(*r, fIsUseLPMCorrection); }
  if (auto* b = dynamic_cast<G4eBremsstrahlungRelModel*>(m)) { SHOW(*b, fUseLPM); }
  (void)p;
}

template <typename M>
void show_manager(M* mm, const G4ParticleDefinition* p, const std::string& at) {
  if (mm == nullptr) { return; }
  for (std::size_t i = 0; i < mm->models.size(); ++i) {
    g_where = at + "/model " + std::to_string(i);
    show_model(mm->models[i], p);
    line("fluctuation model of the manager", i < mm->flucModels.size() ? class_of(mm->flucModels[i]) : "none");
  }
  // What answers in each energy range of the first couple: the manager's own list, after its cuts.
  if (!mm->setOfRegionModels.empty() && mm->setOfRegionModels[0] != nullptr) {
    auto* r = mm->setOfRegionModels[0];
    std::ostringstream s;
    for (int i = 0; i < r->nModelsForRegion; ++i) {
      s << (i ? ", " : "") << class_of(mm->models[r->theListOfModelIndexes[i]]) << " from " << r->lowKineticEnergy[i];
    }
    g_where = at;
    line("models by energy", s.str());
  }
  g_where = at;
}

void show_peaks(const std::vector<G4double>* e) {
  if (e == nullptr) { line("energies of the largest cross section", "null"); return; }
  std::ostringstream s;
  s.precision(8);
  for (double x : *e) { s << x << " "; }
  line("energies of the largest cross section", s.str());
}

void show_hadronic(G4HadronicProcess* h, const G4ParticleDefinition* p) {
  const std::string at = g_where;
  SHOW(*h, fXSType); SHOW(*h, useIntegralXS); SHOW(*h, aScaleFactor); SHOW(*h, minKinEnergy);
  SHOW(*h, epReportLevel); SHOW(*h, epCheckLevels.first); SHOW(*h, epCheckLevels.second);
  SHOW(*h, theBias.size());
  show_peaks(h->theEnergyOfCrossSectionMax);
  // Asked last first: the data sets in the order the store holds them.
  int i = 0;
  for (G4VCrossSectionDataSet* d : h->theCrossSectionDataStore->dataSetList) {
    g_where = at + "/data set " + std::to_string(i++);
    line("class", class_of(d));
    line("name", d->GetName());
    SHOW(*d, minKinEnergy); SHOW(*d, maxKinEnergy); SHOW(*d, isForAllAtomsAndEnergies);
  }
  i = 0;
  for (G4HadronicInteraction* m : h->theEnergyRangeManager.theHadronicInteraction) {
    g_where = at + "/model " + std::to_string(i++);
    line("class", class_of(m));
    line("name", m->GetModelName());
    SHOW(*m, theMinEnergy); SHOW(*m, theMaxEnergy); SHOW(*m, isBlocked); SHOW(*m, recoilEnergyThreshold);
    SHOW(*m, theMinEnergyList.size()); SHOW(*m, theMaxEnergyList.size());
    SHOW(*m, theMinEnergyListElements.size()); SHOW(*m, theMaxEnergyListElements.size());
    SHOW(*m, theBlockedList.size()); SHOW(*m, theBlockedListElements.size());
  }
  g_where = at;
  (void)p;
}

void show_process(G4VProcess* pr, const G4ParticleDefinition* p, const std::string& at) {
  g_where = at;
  line("class", class_of(pr));
  SHOW(*pr, GetProcessType()); SHOW(*pr, GetProcessSubType()); SHOW(*pr, thePILfactor);
  if (auto* l = dynamic_cast<G4VEnergyLossProcess*>(pr)) {
    line("base particle", l->baseParticle ? l->baseParticle->GetParticleName() : "none");
    line("secondary", l->secondaryParticle ? l->secondaryParticle->GetParticleName() : "none");
    line("fluctuation model", class_of(l->fluctModel));
    SHOW(*l, fXSType); SHOW(*l, lossFluctuationFlag); SHOW(*l, spline); SHOW(*l, isIon); SHOW(*l, isIonisation);
    SHOW(*l, lowestKinEnergy); SHOW(*l, minKinEnergy); SHOW(*l, maxKinEnergy); SHOW(*l, nBins);
    SHOW(*l, linLossLimit); SHOW(*l, dRoverRange); SHOW(*l, finalRange); SHOW(*l, lambdaFactor);
    SHOW(*l, biasFactor); SHOW(*l, massRatio); SHOW(*l, nSCoffRegions); SHOW(*l, rndmStepFlag);
    SHOW(*l, useDeexcitation); SHOW(*l, baseMat); SHOW(*l, mainSecondaries);
    SHOW(*l, subcutProducer); SHOW(*l, biasManager); SHOW(*l, atomDeexcitation);
    show_table("dE/dx table", l->theDEDXTable); show_table("ionisation table", l->theIonisationTable);
    show_table("range table", l->theRangeTableForLoss); show_table("inverse range table", l->theInverseRangeTable);
    show_table("lambda table", l->theLambdaTable);
    show_peaks(l->theEnergyOfCrossSectionMax);
    SHOW(*l, fXSpeaks);
    show_manager(l->modelManager, p, at);
  } else if (auto* e = dynamic_cast<G4VEmProcess*>(pr)) {
    line("secondary", e->secondaryParticle ? e->secondaryParticle->GetParticleName() : "none");
    SHOW(*e, fXSType); SHOW(*e, minKinEnergy); SHOW(*e, maxKinEnergy); SHOW(*e, minKinEnergyPrim);
    SHOW(*e, lambdaFactor); SHOW(*e, biasFactor); SHOW(*e, nLambdaBins); SHOW(*e, buildLambdaTable);
    SHOW(*e, applyCuts); SHOW(*e, startFromNull); SHOW(*e, splineFlag); SHOW(*e, isIon); SHOW(*e, baseMat);
    SHOW(*e, mainSecondaries); SHOW(*e, biasManager);
    show_table("lambda table", e->theLambdaTable); show_table("high energy lambda table", e->theLambdaTablePrim);
    show_peaks(e->theEnergyOfCrossSectionMax);
    show_manager(e->modelManager, p, at);
  } else if (auto* m = dynamic_cast<G4VMultipleScattering*>(pr)) {
    SHOW(*m, facrange); SHOW(*m, lowestKinEnergy); SHOW(*m, geomMin); SHOW(*m, minDisplacement2);
    SHOW(*m, stepLimit); SHOW(*m, latDisplacement); SHOW(*m, isIon); SHOW(*m, baseMat);
    line("first particle", m->firstParticle ? m->firstParticle->GetParticleName() : "none");
    show_manager(m->modelManager, p, at);
  } else if (auto* h = dynamic_cast<G4HadronicProcess*>(pr)) {
    show_hadronic(h, p);
  } else if (auto* t = dynamic_cast<G4Transportation*>(pr)) {
    SHOW(*t, fThreshold_Warning_Energy); SHOW(*t, fThreshold_Important_Energy); SHOW(*t, fThresholdTrials);
    SHOW(*t, fShortStepOptimisation);
  }
  if (auto* g = dynamic_cast<G4GammaGeneralProcess*>(pr)) {
    SHOW(*g, minPEEnergy); SHOW(*g, minEEEnergy); SHOW(*g, minMMEnergy); SHOW(*g, nLowE); SHOW(*g, nHighE);
    SHOW(*g, splineFlag);
    const std::pair<const char*, G4VProcess*> sub[6] = {{"photoelectric", g->thePhotoElectric},
        {"Compton", g->theCompton}, {"conversion", g->theConversionEE}, {"Rayleigh", g->theRayleigh},
        {"conversion to muons", g->theConversionMM}, {"nuclear", g->theGammaNuclear}};
    for (const auto& s : sub) {
      if (s.second != nullptr) { show_process(s.second, p, at + "/" + s.first); }
    }
  }
  if (auto* n = dynamic_cast<G4NeutronGeneralProcess*>(pr)) {
    SHOW(*n, fMinEnergy); SHOW(*n, fMiddleEnergy); SHOW(*n, fMaxEnergy); SHOW(*n, fTimeLimit);
    SHOW(*n, fXSFactorInel); SHOW(*n, fXSFactorEl); SHOW(*n, nLowE); SHOW(*n, nHighE);
    // 11.1.1 has fElastic, 11.5.0 fElasticP.
    show_process(first_of([](auto& x) -> decltype(x.fElastic) { return x.fElastic; }, [](auto& x) -> decltype(x.fElasticP) { return x.fElasticP; }, *n), p, at + "/elastic");
    show_process(first_of([](auto& x) -> decltype(x.fInelastic) { return x.fInelastic; }, [](auto& x) -> decltype(x.fInelasticP) { return x.fInelasticP; }, *n), p, at + "/inelastic");
    show_process(first_of([](auto& x) -> decltype(x.fCapture) { return x.fCapture; }, [](auto& x) -> decltype(x.fCaptureP) { return x.fCaptureP; }, *n), p, at + "/capture");
  }
}

template <typename P>
void show_em_parameters(P& e) {
  g_where = "G4EmParameters";
  SHOW(e, lossFluctuation); SHOW(e, buildCSDARange); SHOW(e, flagLPM); SHOW(e, cutAsFinalRange); SHOW(e, applyCuts);
  SHOW(e, lateralDisplacement); SHOW(e, lateralDisplacementAlg96); SHOW(e, muhadLateralDisplacement);
  SHOW(e, useAngGeneratorForIonisation); SHOW(e, useMottCorrection); SHOW(e, integral); SHOW(e, birks);
  SHOW(e, fICRU90); SHOW(e, gener); SHOW(e, fSamplingTable); SHOW(e, fPolarisation); SHOW(e, fMuDataFromFile);
  SHOW(e, fPEKShell); SHOW(e, fMscPosiCorr); SHOW(e, onIsolated); SHOW(e, fDNA); SHOW(e, minKinEnergy);
  SHOW(e, maxKinEnergy); SHOW(e, maxKinEnergyCSDA); SHOW(e, max5DEnergyForMuPair); SHOW(e, lowestElectronEnergy);
  SHOW(e, lowestMuHadEnergy); SHOW(e, lowestTripletEnergy); SHOW(e, linLossLimit); SHOW(e, bremsTh);
  SHOW(e, bremsMuHadTh); SHOW(e, lambdaFactor); SHOW(e, factorForAngleLimit); SHOW(e, thetaLimit);
  SHOW(e, energyLimit); SHOW(e, maxNIELEnergy); SHOW(e, rangeFactor); SHOW(e, rangeFactorMuHad);
  SHOW(e, geomFactor); SHOW(e, safetyFactor); SHOW(e, lambdaLimit); SHOW(e, skin); SHOW(e, factorScreen);
  SHOW(e, nbinsPerDecade); SHOW(e, tripletConv); SHOW(e, fTransportationWithMsc); SHOW(e, mscStepLimit);
  SHOW(e, mscStepLimitMuHad); SHOW(e, nucFormfactor); SHOW(e, fSStype); SHOW(e, fFluct);
  SHOW(e, emSaturation); SHOW(e, DirectionalSplitting());
  auto& x = *e.fBParameters;
  SHOW(x, quantumEntanglement); SHOW(x, dRoverRange); SHOW(x, finalRange); SHOW(x, dRoverRangeMuHad);
  SHOW(x, finalRangeMuHad); SHOW(x, dRoverRangeLIons); SHOW(x, finalRangeLIons); SHOW(x, dRoverRangeIons);
  SHOW(x, finalRangeIons);
  auto& c = *e.fCParameters;
  SHOW(c, fluo); SHOW(c, auger); SHOW(c, pixe); SHOW(c, deexIgnoreCut); SHOW(c, fFluoDirectory); SHOW(c, namePIXE);
  SHOW(c, nameElectronPIXE); SHOW(c, dnaMsc);
}

template <typename P>
void show_hadronic_parameters(P& h) {
  g_where = "G4HadronicParameters";
  SHOW(h, fMaxEnergy); SHOW(h, fMinEnergyTransitionFTF_Cascade); SHOW(h, fMaxEnergyTransitionFTF_Cascade);
  SHOW(h, fMinEnergyTransitionQGS_FTF); SHOW(h, fMaxEnergyTransitionQGS_FTF);
  SHOW(h, fEnergyThresholdForHeavyHadrons); SHOW(h, fXSFactorNucleonInelastic); SHOW(h, fXSFactorPionInelastic);
  SHOW(h, fXSFactorHadronInelastic); SHOW(h, fXSFactorNucleonElastic); SHOW(h, fXSFactorPionElastic);
  SHOW(h, fXSFactorHadronElastic); SHOW(h, fXSFactorEM); SHOW(h, fXSFactorLimit); SHOW(h, fEnableBC);
  SHOW(h, fEnableHyperNuclei); SHOW(h, fApplyFactorXS); SHOW(h, fEnableCRCoalescence);
  SHOW(h, fEnableIntegralInelasticXS); SHOW(h, fEnableIntegralElasticXS);
  SHOW(h, fEnableDiffDissociationForBGreater10); SHOW(h, fNeutronGeneral);
  SHOW(h, fTimeThresholdForRadioactiveDecays); SHOW(h, fTypeTablePT);
}

/// What the library prints about itself, line for line.
void show_text(const std::string& where, const std::string& s) {
  g_where = where;
  std::istringstream in(s);
  std::string l;
  std::string before;  // a sentence that goes on in the next line
  while (std::getline(in, l)) {
    while (!l.empty() && l.back() == ' ') { l.pop_back(); }
    if (l.empty() || l.find("====") != std::string::npos) { continue; }
    // The value stands behind a run of blanks; a line without one begins a sentence.
    const auto gap = l.rfind("  ");
    if (gap == std::string::npos || gap < 4) { before = l + " "; continue; }
    std::string name = l.substr(0, l.find_last_not_of(' ', gap) + 1);
    name.erase(0, name.find_first_not_of(' '));
    line(before + name, l.substr(gap + 2));
    before.clear();
  }
}

class Block : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    const char* names[] = {"G4_AIR", "G4_WATER", "G4_A-150_TISSUE", "G4_BONE_COMPACT_ICRU", "G4_Pb", "G4_Galactic"};
    auto* world = new G4LogicalVolume(new G4Box("w", 1000, 1000, 1000), nist->FindOrBuildMaterial(names[0]), "w");
    auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), world, "w", nullptr, false, 0);
    for (int i = 1; i < 6; ++i) {
      auto* l = new G4LogicalVolume(new G4Box(names[i], 50, 50, 50), nist->FindOrBuildMaterial(names[i]), names[i]);
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -600 + 150 * i), l, names[i], world, false, i);
    }
    return top;
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  void GeneratePrimaries(G4Event* e) override { gun_.GeneratePrimaryVertex(e); }
  Gun() {
    gun_.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("e-"));
    gun_.SetParticleEnergy(1);
    gun_.SetParticlePosition(G4ThreeVector(0, 0, -900));
    gun_.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
  }
 private:
  G4ParticleGun gun_;
};

}  // namespace

int main(int argc, char** argv) {
  G4RunManager run;
  run.SetUserInitialization(new Block);
  run.SetUserInitialization(make_qbbc(argc > 2 && std::string(argv[2]) == "repair"));
  run.SetUserAction(new Gun);
  run.Initialize();
  run.BeamOn(1);
  if (argc > 1) { g_out = std::fopen(argv[1], "w"); }
  if (g_out == nullptr) { return 1; }

  show_em_parameters(*G4EmParameters::Instance());
  std::ostringstream s;
  G4EmParameters::Instance()->StreamInfo(s);
  show_text("G4EmParameters::StreamInfo", s.str());
  show_hadronic_parameters(*G4HadronicParameters::Instance());
  std::ostringstream d;
  G4NuclearLevelData::GetInstance()->GetParameters()->StreamInfo(d);
  show_text("G4DeexPrecoParameters", d.str());
  g_where = "atomic de-excitation";
  line("class", class_of(G4LossTableManager::Instance()->AtomDeexcitation()));

  const auto* pct = G4ProductionCutsTable::GetProductionCutsTable();
  g_where = "production cuts";
  line("lowest", text(pct->GetLowEdgeEnergy()));
  line("highest", text(pct->GetHighEdgeEnergy()));
  for (std::size_t i = 0; i < pct->GetTableSize(); ++i) {
    const auto* c = pct->GetMaterialCutsCouple(static_cast<G4int>(i));
    std::ostringstream o;
    o.precision(10);
    for (int k = 0; k < 4; ++k) { o << (*pct->GetEnergyCutsVector(k))[i] << " (" << c->GetProductionCuts()->GetProductionCut(k) << " mm) "; }
    line(c->GetMaterial()->GetName() + " gamma e- e+ proton", o.str());
  }

  std::vector<G4ParticleDefinition*> all;
  auto* it = G4ParticleTable::GetParticleTable()->GetIterator();
  it->reset();
  while ((*it)()) { all.push_back(it->value()); }
  std::sort(all.begin(), all.end(), [](auto* a, auto* b) { return a->GetParticleName() < b->GetParticleName(); });
  for (G4ParticleDefinition* p : all) {
    G4ProcessManager* pm = p->GetProcessManager();
    if (pm == nullptr) { continue; }
    const std::string name = p->GetParticleName();
    g_where = name;
    SHOW(*p, GetApplyCutsFlag()); SHOW(*p, GetPDGStable());
    const G4ProcessVector* pv = pm->GetProcessList();
    for (std::size_t i = 0; i < pv->size(); ++i) {
      G4VProcess* pr = (*pv)[static_cast<G4int>(i)];
      const std::string at = name + "/" + pr->GetProcessName();
      show_process(pr, p, at);
      g_where = at;
      char b[96];
      std::snprintf(b, sizeof b, "at rest %d, along step %d, post step %d", pm->GetProcessOrdering(pr, idxAtRest),
                    pm->GetProcessOrdering(pr, idxAlongStep), pm->GetProcessOrdering(pr, idxPostStep));
      line("ordering", b);
      line("active", text(pm->GetProcessActivation(pr)));
    }
  }
  std::fclose(g_out);
  return 0;
}
