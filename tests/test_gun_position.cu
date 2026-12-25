// SetParticlePosition means the primary starts there, and SetParticleMomentumDirection means it
// travels that way. Both of them exactly.
//
// This exists because of a bug that made one example disagree with itself. examples/B1's
// vis.mac applied `/gun/beamRectangular 8 8 cm`, so that pressing Run in the viewer fired what
// the example fires. Its generator then drew its own beam spot in +-8 cm and called
// SetParticlePosition. The cross-section was still set, so the position was sampled a *second*
// time: +-16 cm against a 20 cm envelope, a third of the beam missing the detector, and 287 pGy
// where the same example in batch - no macro, so no cross-section - gave 429.
//
// Neither number looked wrong on its own. The batch run agreed with Geant4 to 0.015 sigma and
// the interactive run reported a plausible dose. What was wrong was that they were the same
// example.
//
// In Geant4 the question does not arise: G4ParticleGun has no spatial distribution at all, so
// SetParticlePosition cannot be the centre of anything. The distributions here are an
// extension, and an extension that changes what a Geant4 method means is a trap for exactly the
// code most likely to be written - code copied from a Geant4 example.
#include <cstdio>

#include "g4/G4ParticleGun.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4UImanager.hh"
#include "g4/G4UserActions.hh"
#include "g4/Randomize.hh"
#include "no_engine.cuh"

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}

/// The vertex one call to the gun produces.
G4ThreeVector VertexOf(G4ParticleGun& gun) {
  G4Event event(0);
  gun.GeneratePrimaryVertex(&event);
  if (event.GetNumberOfPrimaryVertex() != 1) { return G4ThreeVector(1e30, 1e30, 1e30); }
  return event.GetPrimaryVertex(0)->GetPosition();
}

G4ThreeVector DirectionOf(G4ParticleGun& gun) {
  G4Event event(0);
  gun.GeneratePrimaryVertex(&event);
  if (event.GetNumberOfPrimaryVertex() != 1) { return G4ThreeVector(0, 0, 0); }
  return event.GetPrimaryVertex(0)->GetPrimary(0)->GetMomentumDirection();
}

}  // namespace

int main() {
  G4Random::setTheSeed(12345);
  auto* table = G4ParticleTable::GetParticleTable();

  // ---- a cross-section, then a position: the position wins, exactly.
  {
    G4ParticleGun gun(1);
    gun.SetParticleDefinition(table->FindParticle("gamma"));
    gun.SetParticleEnergy(6 * MeV);
    gun.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    gun.SetBeamCrossSectionRectangular(8 * cm, 8 * cm);
    gun.SetParticlePosition(G4ThreeVector(1 * cm, -2 * cm, -15 * cm));

    // Every vertex at the named point. Sampled a few hundred times, because the failure being
    // guarded against is a *distribution* - one draw could land near the centre by luck.
    bool all_exact = true;
    for (int i = 0; i < 500; ++i) {
      const G4ThreeVector v = VertexOf(gun);
      if (std::abs(v.x() - 1 * cm) > 1e-9 * cm || std::abs(v.y() + 2 * cm) > 1e-9 * cm
          || std::abs(v.z() + 15 * cm) > 1e-9 * cm) {
        all_exact = false;
        std::printf("  vertex %d at (%.4f, %.4f, %.4f) cm, expected (1, -2, -15)\n", i,
                    v.x() / cm, v.y() / cm, v.z() / cm);
        break;
      }
    }
    expect(all_exact, "SetParticlePosition after a beam cross-section gives a point source");
  }

  // ---- the documented order still gives a beam: position, then cross-section.
  {
    G4ParticleGun gun(1);
    gun.SetParticleDefinition(table->FindParticle("gamma"));
    gun.SetParticleEnergy(6 * MeV);
    gun.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    gun.SetParticlePosition(G4ThreeVector(0, 0, -15 * cm));
    gun.SetBeamCrossSectionRectangular(8 * cm, 8 * cm);

    G4double lo_x = 1e30, hi_x = -1e30;
    for (int i = 0; i < 5000; ++i) {
      const G4ThreeVector v = VertexOf(gun);
      if (v.x() < lo_x) { lo_x = v.x(); }
      if (v.x() > hi_x) { hi_x = v.x(); }
      if (std::abs(v.z() + 15 * cm) > 1e-9 * cm) {
        expect(false, "a beam cross-section moved the primary along the beam axis");
        break;
      }
    }
    // Inside the half-width, and filling most of it - a distribution that collapsed to a point
    // would pass a bound check alone.
    expect(hi_x <= 8 * cm && lo_x >= -8 * cm, "beam spot stays inside its half-width");
    expect(hi_x > 7 * cm && lo_x < -7 * cm, "beam spot fills its half-width");
  }

  // ---- an angular spread, then a direction: the direction wins, exactly.
  {
    G4ParticleGun gun(1);
    gun.SetParticleDefinition(table->FindParticle("gamma"));
    gun.SetParticleEnergy(6 * MeV);
    gun.SetParticlePosition(G4ThreeVector(0, 0, 0));
    gun.SetAngularSpread(30 * deg);
    gun.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));

    bool all_exact = true;
    for (int i = 0; i < 500; ++i) {
      const G4ThreeVector d = DirectionOf(gun);
      if (std::abs(d.z() - 1.0) > 1e-9) {
        all_exact = false;
        std::printf("  direction %d is (%.6f, %.6f, %.6f), expected (0, 0, 1)\n", i, d.x(),
                    d.y(), d.z());
        break;
      }
    }
    expect(all_exact, "SetParticleMomentumDirection after an angular spread is unidirectional");
  }

  // ---- an energy spectrum from a file: every primary has an energy of it, in the shares that the file gives. In the published f7a4888 they all had 0 MeV
  // (docs/RISK.md V1130): the sampling had moved to the host and the table's address had not.
  {
    const char* path = "test_gun_position_spectrum.csv";
    FILE* f = std::fopen(path, "w");
    expect(f != nullptr, "the spectrum's file can be written");
    if (f != nullptr) {
      std::fputs("energy,intensity\n1,0\n2,1\n4,3\n10,6\n", f);  // 10% in 1 to 2 MeV, 30% in 2 to 4, 60% in 4 to 10
      std::fclose(f);
      G4ParticleGun gun(1);
      gun.SetParticleDefinition(table->FindParticle("gamma"));
      expect(gun.SetEnergySpectrumFromCSV(path), "the spectrum is read");
      const auto count = [](G4ParticleGun& g, int n, int (&in)[4]) {
        for (int i = 0; i < n; ++i) {
          G4Event event(0);
          g.GeneratePrimaryVertex(&event);
          const G4double e = event.GetPrimaryVertex(0)->GetPrimary(0)->GetKineticEnergy() / MeV;
          ++in[e < 1 || e > 10 ? 3 : e < 2 ? 0 : e < 4 ? 1 : 2];
        }
      };
      int in[4] = {0, 0, 0, 0};
      count(gun, 10000, in);
      std::printf("spectrum: %d, %d, %d of 10,000 in its three bins (1,000, 3,000, 6,000), %d outside\n", in[0], in[1], in[2], in[3]);
      // Five standard deviations of each share: 150, 229 and 245.
      expect(in[3] == 0 && std::abs(in[0] - 1000) < 150 && std::abs(in[1] - 3000) < 230 && std::abs(in[2] - 6000) < 245,
             "the primaries' energies follow the spectrum");
      // A copy of the gun has a table of its own, whatever becomes of the first one's.
      G4ParticleGun copy = gun;
      f = std::fopen(path, "w");
      if (f != nullptr) { std::fputs("20,1\n30,1\n40,1\n50,1\n60,1\n", f); std::fclose(f); }
      expect(gun.SetEnergySpectrumFromCSV(path), "a second, longer spectrum is read");
      int of_copy[4] = {0, 0, 0, 0}, of_gun[4] = {0, 0, 0, 0};
      count(copy, 100, of_copy);
      count(gun, 100, of_gun);
      expect(of_copy[3] == 0 && of_gun[3] == 100, "each gun samples its own spectrum");
      // During a run a file is read once, however often it is named (the builder names it for every event), and again after it.
      G4ParticleGun::Spectra().running = true;
      expect(gun.SetEnergySpectrumFromCSV(path) && std::remove(path) == 0 && gun.SetEnergySpectrumFromCSV(path), "a file is read once a run");
      G4ParticleGun::Spectra() = {};
      expect(!gun.SetEnergySpectrumFromCSV(path), "after the run the file is read again, and it is gone");

      // G4ParticleGun(n): n particles on one vertex (V1131).
      G4ParticleGun three(3);
      three.SetParticleDefinition(table->FindParticle("gamma"));
      three.SetParticleEnergy(6 * MeV);
      G4Event event(0);
      three.GeneratePrimaryVertex(&event);
      expect(event.GetNumberOfPrimaryVertex() == 1 && event.GetPrimaryVertex(0)->GetNumberOfParticle() == 3, "G4ParticleGun(3) makes three particles");
    }
  }

  // ---- what a new gun is, and what the commands refuse, as in Geant4
  {
    G4ParticleGun gun(table->FindParticle("proton"), 3);
    expect(gun.GetNumberOfParticles() == 3 && gun.GetParticleDefinition()->GetParticleName() == "proton", "the gun of a particle and a number");
    expect(DirectionOf(gun) == G4ThreeVector(1, 0, 0) && gun.GetParticleEnergy() == 1 * GeV, "a new gun shoots 1 GeV along +x");
    G4UImanager* const ui = G4UImanager::GetUIpointer();
    const struct { const char* cmd; G4int code; } rows[] = {{"/gun/direction 0 0 0", 399}, {"/gun/number 0", 399}, {"/gun/momentum 0 0 0", 399}, {"/gun/energy 6 cm", 1},
        {"/gun/time 5 mm", 1}, {"/gun/polarization 1 0 0", 1}, {"/gun/polarization 0 0 0", 0}, {"/gun/time 7", 0}, {"/gun/momentumAmp 5", 0}, {"/gun/direction 0 2 0", 0}};
    for (const auto& r : rows) { expect(ui->ApplyGunCommand(&gun, r.cmd) == r.code, r.cmd); }
    expect(gun.GetParticleTime() == 7 * ns && gun.GetParticleMomentum() == 5 * GeV && DirectionOf(gun) == G4ThreeVector(0, 1, 0) && gun.GetNumberOfParticles() == 3,
           "the commands set the gun, the refused ones nothing");
  }

  // ---- the time and the momentum
  {
    G4ParticleGun gun(2);
    gun.SetParticleDefinition(table->FindParticle("proton"));
    gun.SetParticleTime(20 * us);
    gun.SetParticleMomentum(G4ThreeVector(0, 3 * GeV, 4 * GeV));
    G4Event event(0);
    gun.GeneratePrimaryVertex(&event);
    const auto& v = *event.GetPrimaryVertex(0);
    const G4double m = 938.272013;  // G4Proton
    const G4double e = std::sqrt(25e6 + m * m) - m;
    expect(v.GetT0() == 20000., "the vertex has the gun's time");
    expect(std::fabs(v.GetPrimary(1)->GetKineticEnergy() / e - 1) < 1e-14 && std::fabs(v.GetPrimary(1)->GetMomentumDirection().y() - 0.6) < 1e-15,
           "a momentum of 5 GeV gives its energy and direction");
    gun.SetParticleDefinition(table->FindParticle("gamma"));
    expect(gun.GetParticleEnergy() == 5 * GeV && gun.GetParticleMomentum() == 5 * GeV, "another particle keeps the momentum, as in Geant4");
    gun.SetParticleEnergy(1 * MeV);
    gun.SetParticleDefinition(table->FindParticle("proton"));
    expect(gun.GetParticleEnergy() == 1 * MeV && gun.GetParticleMomentum() == 0, "after SetParticleEnergy it keeps the energy");
  }

  if (failures == 0) { std::printf("test_gun_position: OK\n"); }
  return (failures == 0) ? 0 : 1;
}
