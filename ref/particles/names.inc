// The names that both programs ask for: those of g4gpu::particle_name, three that nothing here transports, and one that is no particle.
namespace particles {
const char* const names[] = {"gamma", "e-", "e+", "mu-", "mu+", "pi+", "pi-", "kaon+", "kaon-", "proton", "anti_proton", "alpha", "He3", "GenericIon", "neutron", "pi0", "deuteron", "triton", "nu_e", "anti_nu_e", "nu_mu",
                             "anti_nu_mu", "nu_tau", "anti_nu_tau", "kaon0L", "kaon0S", "lambda", "sigma+", "sigma-", "xi-", "sigma0", "xi0", "omega-", "anti_lambda", "anti_sigma+", "anti_sigma0", "anti_sigma-", "anti_xi0",
                             "anti_xi-", "anti_omega-", "anti_neutron", "anti_deuteron", "anti_triton", "anti_He3", "anti_alpha", "eta", "eta_prime", "geantino", "chargedgeantino", "opticalphoton", "no_such_particle"};
const int ions[][2] = {{1, 1}, {1, 2}, {2, 4}, {3, 7}, {6, 12}, {6, 14}, {8, 16}, {26, 56}, {27, 60}, {92, 238}, {55, 137}, {0, 4}, {4, 0}};
/// What a primary particle makes of a momentum, and that vertices and particles can be changed after they were given away; the same program for both sides.
template <typename Print>
void primaries(Print print) {
  const auto say = [&print](const char* what, const G4PrimaryParticle& p) {
    char t[400];
    std::snprintf(t, sizeof t, "P %s %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g", what, p.GetPDGcode(), p.GetMomentumDirection().x(), p.GetMomentumDirection().y(), p.GetMomentumDirection().z(), p.GetKineticEnergy(),
                  p.GetTotalEnergy(), p.GetTotalMomentum(), p.GetPx(), p.GetPz(), p.GetMass(), p.GetCharge());
    print(t);
  };
  auto* const table = G4ParticleTable::GetParticleTable();
  for (const char* const name : {"gamma", "e-", "proton", "alpha", "geantino"}) {
    auto* const d = table->FindParticle(name);
    say("momentum", G4PrimaryParticle(d, 1.5, -20.25, 300.125));
    say("no_momentum", G4PrimaryParticle(d, 0, 0, 0));
    say("four", G4PrimaryParticle(d, 100, 200, 300, 4000));
    say("four_too_little_energy", G4PrimaryParticle(d, 100, 200, 300, 10));
    G4PrimaryParticle p(d);
    say("alone", p);
    p.SetTotalEnergy(1000);
    p.SetMomentumDirection(G4ThreeVector(0, 0.6, 0.8));
    say("total_energy", p);
    p.SetMass(20);
    p.SetMomentum(3, 4, 0);
    say("own_mass", p);
  }
  G4PrimaryParticle p;
  say("nothing", p);
  p.SetKineticEnergy(7);
  say("energy_first", p);
  p.SetPDGcode(2212);
  say("then_a_proton", p);
  say("by_number", G4PrimaryParticle(-13, 10, 20, 30));
  G4Event event(5);
  auto* const vertex = new G4PrimaryVertex(1, 2, 3, 4);
  event.AddPrimaryVertex(vertex);
  auto* const late = new G4PrimaryParticle(table->FindParticle("e-"), 0, 0, 2);
  vertex->SetPrimary(late);
  vertex->SetPrimary(new G4PrimaryParticle(22, 0, 5, 0));
  late->SetWeight(0.25);
  event.GetPrimaryVertex()->GetPrimary(1)->SetKineticEnergy(9);
  event.GetPrimaryVertex()->SetT0(6);
  char t[200];
  std::snprintf(t, sizeof t, "E %d %d %d %g %g %g %g %d %d", event.GetEventID(), event.GetNumberOfPrimaryVertex(), vertex->GetNumberOfParticle(), event.GetPrimaryVertex(0)->GetPrimary(0)->GetWeight(),
                event.GetPrimaryVertex(0)->GetPrimary(1)->GetKineticEnergy(), vertex->GetT0(), event.GetPrimaryVertex()->GetZ0(), int(event.GetPrimaryVertex(1) == nullptr), int(vertex->GetPrimary(2) == nullptr));
  print(t);
}
}  // namespace particles
