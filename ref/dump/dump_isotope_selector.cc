// P52: which isotope of a natural element each G4PARTICLEXS data set of QBBC takes, where on [0, 1] the choice
// changes hands, and how many uniforms it costs.
//
//   isotope_selector.csv   dataset,particle,Z,energy_MeV,i,A,threshold,draws
//       `threshold` is the largest uniform for which SelectIsotope returns isotope i or an earlier one, by
//       bisection on the uniform; `draws` the uniforms of one call. All natural elements of Z = 1 to 92 with
//       more than one isotope, and two enriched ones (Al 26/27, Np 236/237) without isotope files, below, at and above the 20 MeV where the isotope files end.
//       tests/test_isotope_selector.cu gives the port's own target draw the same energies.
#include "dump_registry.hh"

#include <cmath>
#include <cstdio>
#include <map>
#include <string>

#include "CLHEP/Random/RandomEngine.h"
#include "G4CrossSectionDataSetRegistry.hh"
#include "G4CrossSectionDataStore.hh"
#include "G4Element.hh"
#include "G4HadronicProcess.hh"
#include "G4Isotope.hh"
#include "G4NistManager.hh"
#include "G4ParticleTable.hh"
#include "G4ProcessManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4VCrossSectionDataSet.hh"
#include "Randomize.hh"

namespace {

class Counted : public CLHEP::HepRandomEngine {
 public:
  double flat() override { ++n; return x; }
  void flatArray(const int size, double* vect) override {
    for (int i = 0; i < size; ++i) { vect[i] = flat(); }
  }
  void setSeed(long, int) override {}
  void setSeeds(const long*, int) override {}
  void saveStatus(const char[]) const override {}
  void restoreStatus(const char[]) override {}
  void showStatus() const override {}
  std::string name() const override { return "Counted"; }
  double x = 0;
  int n = 0;
};

/// The data set the particle's inelastic process asks first. The neutron's and the photon's sit inside the
/// general processes and are taken from the registry, where each is the only one of its name.
G4VCrossSectionDataSet* data_set_of(const G4ParticleDefinition* part, const char* name) {
  const G4ProcessVector* v = part->GetProcessManager()->GetProcessList();
  for (std::size_t i = 0; i < v->size(); ++i) {
    auto* p = dynamic_cast<G4HadronicProcess*>((*v)[static_cast<G4int>(i)]);
    if (p == nullptr || p->GetCrossSectionDataStore()->GetDataSetList().empty()) { continue; }
    G4VCrossSectionDataSet* d = p->GetCrossSectionDataStore()->GetDataSetList().back();
    if (d->GetName() == name) { return d; }
  }
  return G4CrossSectionDataSetRegistry::Instance()->GetCrossSectionDataSet(name, false);
}

/// 30% of isotope a and 70% of b: elements for which the classes have no range of isotopes, which no natural
/// element with more than one isotope is.
const G4Element* enriched(int z, int a, int b) {
  static std::map<int, G4Element*> made;
  G4Element*& e = made[z];
  if (e == nullptr) {
    const std::string s = "isotope_selector_" + std::to_string(z);
    e = new G4Element(s, s, 2);
    e->AddIsotope(new G4Isotope(s + "a", z, a), 0.3);
    e->AddIsotope(new G4Isotope(s + "b", z, b), 0.7);
  }
  return e;
}

void dump_isotope_selector(const DumpContext&) {
  FILE* f = std::fopen("isotope_selector.csv", "w");
  if (f == nullptr) { return; }
  std::fprintf(f, "dataset,particle,Z,energy_MeV,i,A,threshold,draws\n");
  Counted engine;
  CLHEP::HepRandomEngine* saved = CLHEP::HepRandom::getTheEngine();
  const struct { const char* set; const char* particle; } ask[] = {
      {"G4ParticleInelasticXS", "proton"}, {"G4ParticleInelasticXS", "deuteron"},
      {"G4ParticleInelasticXS", "triton"}, {"G4ParticleInelasticXS", "He3"},
      {"G4ParticleInelasticXS", "alpha"}, {"G4NeutronInelasticXS", "neutron"},
      {"G4NeutronElasticXS", "neutron"}, {"G4NeutronCaptureXS", "neutron"}, {"GammaNuclearXS", "gamma"}};
  for (const auto& q : ask) {
    const G4ParticleDefinition* part = G4ParticleTable::GetParticleTable()->FindParticle(q.particle);
    G4VCrossSectionDataSet* set = data_set_of(part, q.set);
    if (set == nullptr) { std::printf("isotope_selector: no %s of %s\n", q.set, q.particle); continue; }
    std::printf("isotope_selector: %s of %s is \"%s\"\n", q.set, q.particle, set->GetName().c_str());
    for (int z = 1; z <= 93; ++z) {
      const G4Element* el = (z == 13)   ? enriched(13, 26, 27)
                            : (z == 93) ? enriched(93, 236, 237)
                                        : G4NistManager::Instance()->FindOrBuildElement(z);
      if (el == nullptr || el->GetNumberOfIsotopes() < 2) { continue; }
      const int n = static_cast<int>(el->GetNumberOfIsotopes());
      for (const double e : {1.0, 14.0, 19.999, 20.0, 20.001, 60.0, 149.0, 151.0, 1000.0, 1.0e5}) {
        // The capture and the photon's data sets are asked where their processes run.
        if (std::string(q.set) == "G4NeutronCaptureXS" && e >= 20.0) { continue; }
        // The first call may read the element's file; only what comes after it is measured.
        G4DynamicParticle dp(part, G4ThreeVector(0, 0, 1), e * MeV);
        set->GetElementCrossSection(&dp, z, nullptr);
        CLHEP::HepRandom::setTheEngine(&engine);
        const auto index = [&](double x) {
          engine.x = x;
          engine.n = 0;
          const G4Isotope* iso = set->SelectIsotope(el, dp.GetKineticEnergy(), dp.GetLogKineticEnergy());
          int i = 0;
          while (i < n - 1 && el->GetIsotope(i) != iso) { ++i; }
          return i;
        };
        for (int i = 0; i < n - 1; ++i) {
          double a = 0, b = 1;
          for (int s = 0; s < 60; ++s) {
            const double c = 0.5 * (a + b);
            (index(c) <= i ? a : b) = c;
          }
          std::fprintf(f, "%s,%s,%d,%.17g,%d,%d,%.17g,%d\n", q.set, q.particle, z, e, i,
                       el->GetIsotope(i)->GetN(), a, engine.n);
        }
        CLHEP::HepRandom::setTheEngine(saved);
      }
    }
  }
  std::fclose(f);
}

}  // namespace

G4GPU_REGISTER_DUMP("isotope_selector", "isotope_selector.csv", dump_isotope_selector);
