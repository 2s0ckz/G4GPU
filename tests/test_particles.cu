// What a program can ask of a particle, of an ion and of a primary particle, against a running Geant4 11.1.1 (ref/particles; docs/RISK.md V1203). Host only.
//
// And the masses and charges of the transport's kernels against these. test_particles -refuse null | life runs into a refusal each.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "g4/G4AntiNeutron.hh"
#include "g4/G4ChargedGeantino.hh"
#include "g4/G4Electron.hh"
#include "g4/G4Event.hh"
#include "g4/G4GenericIon.hh"
#include "g4/G4IonTable.hh"
#include "g4/G4ParticleGun.hh"
#include "g4/G4ParticleTable.hh"
#include "g4/G4ParticleTypes.hh"
#include "g4/G4PrimaryParticle.hh"
#include "g4/G4PrimaryVertex.hh"
#include "g4/G4Proton.hh"
#include "../ref/particles/names.inc"

namespace {
int g_fails = 0;
void check(bool ok, const std::string& what) {
  if (!ok) { std::printf("  FAIL %s\n", what.c_str()); }
  g_fails += !ok;
}
std::vector<std::string> g_mine;
template <typename... A>
void say(const char* format, A... a) {
  char t[500];
  std::snprintf(t, sizeof t, format, a...);
  g_mine.push_back(t);
}
/// The four that a nuclide has in Geant4's own table alone are refused here (a program that asks ends), so the ions' lines are compared without them.
void line(const char* asked, const G4ParticleDefinition* d) {
  if (d == nullptr) {
    say("@ %s none", asked);
    return;
  }
  if (d->GetIonZA() != 0) {
    say("@ %s %s %s %d %d %.17g ? ? %d ? %d %d %d ? %.17g", d->GetParticleName().c_str(), d->GetParticleType().c_str(), d->GetParticleSubType().c_str(), d->GetPDGEncoding(), d->GetAntiPDGEncoding(), d->GetPDGCharge(),
        int(d->IsShortLived()), d->GetBaryonNumber(), d->GetLeptonNumber(), int(d->IsGeneralIon()), d->GetPDGMass());
  } else {
    say("@ %s %s %s %d %d %.17g %.17g %d %d %d %d %d %d %.17g %.17g", d->GetParticleName().c_str(), d->GetParticleType().c_str(), d->GetParticleSubType().c_str(), d->GetPDGEncoding(), d->GetAntiPDGEncoding(), d->GetPDGCharge(),
        d->GetPDGLifeTime(), int(d->GetPDGStable()), int(d->IsShortLived()), d->GetPDGiSpin(), d->GetBaryonNumber(), d->GetLeptonNumber(), int(d->IsGeneralIon()), d->GetPDGMagneticMoment(), d->GetPDGMass());
  }
  say("@@ %d %d", d->GetAtomicNumber(), d->GetAtomicMass());
}
/// Word by word; a "?" agrees with anything.
bool same(const std::string& a, const std::string& b) {
  std::size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    const std::string x = a.substr(i, a.find(' ', i) - i), y = b.substr(j, b.find(' ', j) - j);
    if (x != y && x != "?") { return false; }
    i = i + x.size() + 1;
    j = j + y.size() + 1;
    if ((i > a.size()) != (j > b.size())) { return false; }
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  auto* const table = G4ParticleTable::GetParticleTable();
  if (argc > 2 && std::strcmp(argv[1], "-refuse") == 0) {
    G4ParticleGun gun;
    if (std::strcmp(argv[2], "null") == 0) { gun.SetParticleDefinition(table->FindParticle("no_such_particle")); }
    if (std::strcmp(argv[2], "life") == 0) { table->GetIonTable()->GetIon(6, 14)->GetPDGLifeTime(); }
    std::printf("not refused\n");
    return 0;
  }
  for (const char* const n : particles::names) { line(n, table->FindParticle(n)); }
  auto* const ions = G4IonTable::GetIonTable();
  for (const auto& za : particles::ions) {
    auto* const d = ions->GetIon(za[0], za[1], 0.0);
    line("ion", d);
    if (d != nullptr) {
      say("M %d %d %.17g %.17g %d %s", za[0], za[1], G4IonTable::GetNucleusMass(za[0], za[1]), G4IonTable::GetIonMass(za[0], za[1]), G4IonTable::GetNucleusEncoding(za[0], za[1]),
          ions->GetIon(G4IonTable::GetNucleusEncoding(za[0], za[1])) == d ? "same" : "other");
    }
  }
  particles::primaries([](const char* l) { g_mine.push_back(l); });

  std::ifstream in("ref/particles/g4_particles.txt");
  std::vector<std::string> theirs;
  for (std::string l; std::getline(in, l);) {
    if (!l.empty() && l.back() == '\r') { l.pop_back(); }
    theirs.push_back(l);
  }
  check(!theirs.empty() && theirs.size() == g_mine.size(), std::to_string(g_mine.size()) + " lines, 11.1.1 has " + std::to_string(theirs.size()));
  int equal = 0;
  for (std::size_t i = 0; i < g_mine.size() && i < theirs.size(); ++i) {
    const bool ok = same(g_mine[i], theirs[i]);
    check(ok, "\n    here   " + g_mine[i] + "\n    11.1.1 " + theirs[i]);
    equal += ok;
  }
  std::printf("%d of %d lines agree with 11.1.1 in every digit\n", equal, static_cast<int>(theirs.size()));

  // The class of a particle, the table and the number lead to one object: programs compare pointers.
  check(G4Electron::Electron() == table->FindParticle("e-") && G4Electron::ElectronDefinition() == table->FindParticle(11) && G4Electron::Definition() == table->FindAntiParticle("e+"), "G4Electron is another particle than \"e-\"");
  check(G4Proton::Proton() == ions->GetIon(1, 1) && G4GenericIon::GenericIon() == table->FindParticle("GenericIon") && G4AntiNeutron::AntiNeutron() == table->FindAntiParticle(2112), "a class gives another particle than its name");
  check(table->FindParticle(0) == nullptr && table->GetParticle(-1) == nullptr && table->GetParticle(table->entries()) == nullptr && ions->GetIon(10060120) == nullptr && !table->contains("ion") && table->contains("geantino"), "the table's answers for what is not there");
  int named = 0;
  for (G4int i = 0; i < table->entries(); ++i) { named += table->FindParticle(table->GetParticleName(i)) == table->GetParticle(i); }
  check(named == table->entries(), "a name of the table finds another particle");

  // The kernels' own table. Its masses are written in MeV and Geant4's in GeV times 1000, which may differ in the last digit.
  int species = 0, digit = 0;
  for (G4int i = 0; i < table->entries(); ++i) {
    const G4ParticleDefinition* const d = table->GetParticle(i);
    if (!d->IsTransported()) { continue; }
    const auto k = g4gpu::particle_def<double>(d->GetType());
    ++species;
    digit += k.mass != d->GetPDGMass();
    check(std::fabs(k.mass - d->GetPDGMass()) <= 2.3e-16 * k.mass && k.charge == d->GetPDGCharge(), "the kernels have another mass or charge for " + d->GetParticleName());
  }
  std::printf("%d species of the kernels: charge and mass are Geant4's, %d masses but for the last digit\n", species, digit);
  check(species == static_cast<int>(g4gpu::ParticleType::kNumTypes), "not every species of the kernels is in the table");

  // The mass that a run accepts: that of the particle, or four numbers that round to it.
  const auto* const p = G4Proton::Proton();
  G4PrimaryParticle a(p, 30, 40, 50, std::sqrt(30. * 30 + 40 * 40 + 50 * 50 + p->GetPDGMass() * p->GetPDGMass()));
  check(a.HasMassOfParticle(), "a proton of four consistent numbers has another mass");
  check(G4PrimaryParticle(G4Gamma::Gamma(), 0.6, 0.8, 0, std::sqrt(0.6 * 0.6 + 0.8 * 0.8) * (1 + 2e-16)).HasMassOfParticle(), "a photon's four numbers give it a mass");
  check(!G4PrimaryParticle(p, 30, 40, 50, 940.9).HasMassOfParticle(), "a proton with 3 MeV too little passes for one");
  a.SetMass(938.);
  check(!a.HasMassOfParticle(), "a mass of 938 passes for that of a proton");
  std::printf(g_fails == 0 ? "test_particles: OK\n" : "test_particles: %d FAILED\n", g_fails);
  return g_fails == 0 ? 0 : 1;
}
