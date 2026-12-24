// G4ParticleGun, G4GeneralParticleSource and the distributions of Randomize.hh against 11.1.1, one primary after another (docs/RISK.md V1200, V1201).
//
// ref/primaries/cases.inc has the commands and is compiled into Geant4's program too, with the same random engine. ref/primaries/g4_primaries.txt holds what came out there:
// the code of each command, the first primaries in all digits, and over 2,000 events of each case a sum that changes with any number that is not the same as a float.
// Host only. test_gps -shoot <commands...> runs one source by itself, for the refusals that end the program.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "g4/G4GeneralParticleSource.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4RandomDirection.hh"
#include "g4/G4Solids.hh"
#include "g4/G4UImanager.hh"
#include "g4/QBBC.hh"

namespace g4gpu::host {
template <typename R, typename H>
void TransportEngine<R, H>::Upload(const g4::FlatScene&, int, int) {}
template <typename R, typename H>
RunStats TransportEngine<R, H>::BeamOn(int, const Primary<R>*, unsigned long long, std::vector<double>&, std::vector<double>&, vis::TrajectoryBuffer, EventSink*, long long) { return {}; }
template <typename R, typename H>
void TransportEngine<R, H>::Free() {}
template class TransportEngine<double, G4StepHook>;
}  // namespace g4gpu::host

#include "../ref/primaries/cases.inc"
#include "../ref/primaries/both.inc"

namespace {
int g_fails = 0;
void check(bool ok, const std::string& what) {
  if (!ok) { std::printf("  FAIL %s\n", what.c_str()); }
  g_fails += !ok;
}

class Engine : public CLHEP::HepRandomEngine {
 public:
  G4double flat() override { return n.next(); }
  const char* name() const override { return "Engine"; }
  void setSeed(long, int) override {}
  void setSeeds(const long*, int) override {}
  primaries::Numbers n;
};
class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override { return primaries::world(); }
};

/// The last digit may be another library's: the numbers of a line may differ by 1e-13 of themselves.
bool same(const std::string& a, const std::string& b) {
  if (a == b) { return true; }
  std::istringstream x(a), y(b);
  std::string p, q;
  while (x >> p) {
    if (!(y >> q)) { return false; }
    char *e1 = nullptr, *e2 = nullptr;
    const double u = std::strtod(p.c_str(), &e1), v = std::strtod(q.c_str(), &e2);
    if (*e1 != 0 || *e2 != 0) {
      if (p != q) { return false; }
    } else if (std::fabs(u - v) > 1e-13 * (1 + std::fabs(v))) { return false; }
  }
  return !(y >> q);
}
}  // namespace

int main(int argc, char** argv) {
  G4RunManager rm;
  rm.SetUserInitialization(new Detector);
  rm.SetUserInitialization(new QBBC);
  rm.Initialize();
  G4ParticleGun gun;
  rm.SetGun(&gun);
  G4GeneralParticleSource gps;
  auto* const engine = new Engine;
  G4Random::setTheEngine(engine);
  auto* const ui = G4UImanager::GetUIpointer();
  if (argc > 1 && std::string(argv[1]) == "-shoot") {
    for (int i = 2; i < argc; ++i) { std::printf("code %d\n", ui->ApplyCommand(argv[i])); }
    G4Event e(0);
    gps.GeneratePrimaryVertex(&e);
    std::printf("shot\n");
    return 0;
  }

  const std::vector<std::string> mine = primaries::run([&](const std::string& s) { return ui->ApplyCommand(s); },
      [&](bool of_gun, int i, std::vector<primaries::Primary>& out) {
        G4Event e(i);
        if (of_gun) { gun.GeneratePrimaryVertex(&e); } else { gps.GeneratePrimaryVertex(&e); }
        for (int v = 0; v < e.GetNumberOfPrimaryVertex(); ++v) {
          const G4PrimaryVertex& x = e.GetPrimaryVertex(v);
          for (int k = 0; k < x.GetNumberOfParticle(); ++k) {
            const G4PrimaryParticle& p = x.GetPrimary(k);
            const G4ThreeVector &d = p.GetMomentumDirection(), &at = x.GetPosition();
            out.push_back({i, {at.x(), at.y(), at.z(), d.x(), d.y(), d.z(), p.GetKineticEnergy(), x.GetT0()}, p.GetParticleDefinition()->GetParticleName()});
          }
        }
      },
      [&](std::uint64_t s) { engine->n.s = s; }, primaries::draw);

  const char* const dir = std::getenv("G4GPU_ORACLE");
  std::ifstream in(std::string(dir != nullptr ? dir : "ref/oracle") + "/../primaries/g4_primaries.txt");
  std::vector<std::string> theirs;
  for (std::string l; std::getline(in, l);) { theirs.push_back(l); }
  check(!theirs.empty(), "ref/primaries/g4_primaries.txt cannot be read");
  check(mine.size() == theirs.size(), std::to_string(mine.size()) + " lines, 11.1.1 has " + std::to_string(theirs.size()));
  std::string where;
  int cases = 0, commands = 0, sums = 0, bits = 0, sets = 0;
  for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
    const std::string &a = mine[i], &b = theirs[i];
    if (b.rfind("CASE ", 0) == 0 || b.rfind("DRAW ", 0) == 0) { where = b; ++cases; }
    commands += b.find(" -> ") != std::string::npos;
    sums += b.rfind("SUM ", 0) == 0;
    if (b.rfind("BITS ", 0) == 0) { ++sets; bits += a == b;
      if (a != b) { std::printf("  the last digit: %s\n", where.c_str()); }
      continue;
    }
    if (!same(a, b)) { check(false, where + "\n         here   " + a + "\n         11.1.1 " + b); }
  }
  std::printf("%d cases, %d commands and %d sums over 2,000 events compared; %d of %d sets of numbers agree in every bit\n", cases, commands, sums, bits, sets);

  // ---- what 11.1.1 does and this does not: refused, and the source stays as it was
  ui->ApplyCommand("/gps/source/clear");
  ui->ApplyCommand("/gps/source/add 1");
  ui->ApplyCommand("/gps/particle proton");
  for (const char* c : {"/gps/ene/type LW", "/gps/ene/type Epn", "/gps/ene/biasAlpha 1", "/gps/source/flatsampling true", "/gps/polarization 1 0 0", "/gps/ion 6 12",
                        "/gps/particle geantino"}) {
    check(ui->ApplyCommand(c) != 0, std::string(c) + " is accepted");
  }
  ui->ApplyCommand("/gps/particle ion");
  check(ui->ApplyCommand("/gps/ion 6 12 6 4438") != 0, "an excited ion is accepted");
  ui->ApplyCommand("/gps/ene/type Lin");
  check(ui->ApplyCommand("/gps/ene/applyEneWeight true") != 0, "/gps/ene/applyEneWeight is accepted");
  ui->ApplyCommand("/gps/ene/type Mono");
  check(gps.GetParticleDefinition()->GetParticleName() == "proton" && gps.GetCurrentSource()->GetEneDist()->GetEnergyDisType() == "Mono", "a refused command changed the source");
  check(ui->GetCurrentValues("/gps/energy") == "Not implemented yet", "the current value of /gps/energy is not 11.1.1's answer");
  // The commands follow the source that is left when theirs is taken away.
  ui->ApplyCommand("/gps/source/add 1");
  gps.DeleteaSource(1);
  check(ui->ApplyCommand("/gps/number 4") == 0 && gps.GetNumberOfParticles() == 4 && gps.GetNumberofSource() == 1, "the commands do not reach the source that is left");

  std::printf(g_fails == 0 ? "test_gps: OK\n" : "test_gps: %d FAILED\n", g_fails);
  return g_fails == 0 ? 0 : 1;
}
