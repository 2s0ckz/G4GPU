// Units, constants and small classes, the same program for Geant4 11.1.1 and for the port (g4_small.cc, tests/test_small.cu; docs/RISK.md V1203): each line of the two must be the same.
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace small_classes {
struct Watcher : G4VStateDependent {
  Watcher(const char* n, G4bool bottom, G4bool answer) : G4VStateDependent(bottom), name(n), answer(answer) {}
  G4bool Notify(G4ApplicationState s) override {
    seen += name + ":" + G4StateManager::GetStateManager()->GetStateString(s) + " ";
    return answer;
  }
  std::string name;
  G4bool answer;
  static inline std::string seen;
};

template <typename Print>
void all(Print print) {
  char t[300];
  const auto number = [&](const char* what, double v) {
    std::snprintf(t, sizeof t, "%s %.17g", what, v);
    print(t);
  };
  // ---- every unit and constant of CLHEP
  number("Bq", CLHEP::Bq);
  number("Ci", CLHEP::Ci);
  number("GBq", CLHEP::GBq);
  number("GeV", CLHEP::GeV);
  number("L", CLHEP::L);
  number("MBq", CLHEP::MBq);
  number("MeV", CLHEP::MeV);
  number("PeV", CLHEP::PeV);
  number("TeV", CLHEP::TeV);
  number("ampere", CLHEP::ampere);
  number("angstrom", CLHEP::angstrom);
  number("atmosphere", CLHEP::atmosphere);
  number("bar", CLHEP::bar);
  number("barn", CLHEP::barn);
  number("becquerel", CLHEP::becquerel);
  number("cL", CLHEP::cL);
  number("candela", CLHEP::candela);
  number("centimeter", CLHEP::centimeter);
  number("centimeter2", CLHEP::centimeter2);
  number("centimeter3", CLHEP::centimeter3);
  number("cm", CLHEP::cm);
  number("cm2", CLHEP::cm2);
  number("cm3", CLHEP::cm3);
  number("coulomb", CLHEP::coulomb);
  number("curie", CLHEP::curie);
  number("dL", CLHEP::dL);
  number("day", CLHEP::day);
  number("deg", CLHEP::deg);
  number("degree", CLHEP::degree);
  number("eV", CLHEP::eV);
  number("e_SI", CLHEP::e_SI);
  number("electronvolt", CLHEP::electronvolt);
  number("eplus", CLHEP::eplus);
  number("farad", CLHEP::farad);
  number("fermi", CLHEP::fermi);
  number("g", CLHEP::g);
  number("gauss", CLHEP::gauss);
  number("gigabecquerel", CLHEP::gigabecquerel);
  number("gigaelectronvolt", CLHEP::gigaelectronvolt);
  number("gram", CLHEP::gram);
  number("gray", CLHEP::gray);
  number("halfpi", CLHEP::halfpi);
  number("henry", CLHEP::henry);
  number("hep_pascal", CLHEP::hep_pascal);
  number("hertz", CLHEP::hertz);
  number("hour", CLHEP::hour);
  number("joule", CLHEP::joule);
  number("kBq", CLHEP::kBq);
  number("keV", CLHEP::keV);
  number("kelvin", CLHEP::kelvin);
  number("kg", CLHEP::kg);
  number("kilobecquerel", CLHEP::kilobecquerel);
  number("kiloelectronvolt", CLHEP::kiloelectronvolt);
  number("kilogauss", CLHEP::kilogauss);
  number("kilogram", CLHEP::kilogram);
  number("kilogray", CLHEP::kilogray);
  number("kilohertz", CLHEP::kilohertz);
  number("kilometer", CLHEP::kilometer);
  number("kilometer2", CLHEP::kilometer2);
  number("kilometer3", CLHEP::kilometer3);
  number("kilovolt", CLHEP::kilovolt);
  number("km", CLHEP::km);
  number("km2", CLHEP::km2);
  number("km3", CLHEP::km3);
  number("liter", CLHEP::liter);
  number("lumen", CLHEP::lumen);
  number("lux", CLHEP::lux);
  number("m", CLHEP::m);
  number("m2", CLHEP::m2);
  number("m3", CLHEP::m3);
  number("mCi", CLHEP::mCi);
  number("mL", CLHEP::mL);
  number("megabecquerel", CLHEP::megabecquerel);
  number("megaelectronvolt", CLHEP::megaelectronvolt);
  number("megahertz", CLHEP::megahertz);
  number("megavolt", CLHEP::megavolt);
  number("meter", CLHEP::meter);
  number("meter2", CLHEP::meter2);
  number("meter3", CLHEP::meter3);
  number("mg", CLHEP::mg);
  number("microampere", CLHEP::microampere);
  number("microbarn", CLHEP::microbarn);
  number("microcurie", CLHEP::microcurie);
  number("microfarad", CLHEP::microfarad);
  number("microgray", CLHEP::microgray);
  number("micrometer", CLHEP::micrometer);
  number("microsecond", CLHEP::microsecond);
  number("milliampere", CLHEP::milliampere);
  number("millibarn", CLHEP::millibarn);
  number("millicurie", CLHEP::millicurie);
  number("millielectronvolt", CLHEP::millielectronvolt);
  number("millifarad", CLHEP::millifarad);
  number("milligram", CLHEP::milligram);
  number("milligray", CLHEP::milligray);
  number("millimeter", CLHEP::millimeter);
  number("millimeter2", CLHEP::millimeter2);
  number("millimeter3", CLHEP::millimeter3);
  number("milliradian", CLHEP::milliradian);
  number("millisecond", CLHEP::millisecond);
  number("minute", CLHEP::minute);
  number("mm", CLHEP::mm);
  number("mm2", CLHEP::mm2);
  number("mm3", CLHEP::mm3);
  number("mole", CLHEP::mole);
  number("mrad", CLHEP::mrad);
  number("ms", CLHEP::ms);
  number("nanoampere", CLHEP::nanoampere);
  number("nanobarn", CLHEP::nanobarn);
  number("nanofarad", CLHEP::nanofarad);
  number("nanometer", CLHEP::nanometer);
  number("nanosecond", CLHEP::nanosecond);
  number("newton", CLHEP::newton);
  number("nm", CLHEP::nm);
  number("ns", CLHEP::ns);
  number("ohm", CLHEP::ohm);
  number("parsec", CLHEP::parsec);
  number("pc", CLHEP::pc);
  number("perCent", CLHEP::perCent);
  number("perMillion", CLHEP::perMillion);
  number("perThousand", CLHEP::perThousand);
  number("petaelectronvolt", CLHEP::petaelectronvolt);
  number("pi", CLHEP::pi);
  number("pi2", CLHEP::pi2);
  number("picobarn", CLHEP::picobarn);
  number("picofarad", CLHEP::picofarad);
  number("picosecond", CLHEP::picosecond);
  number("ps", CLHEP::ps);
  number("rad", CLHEP::rad);
  number("radian", CLHEP::radian);
  number("s", CLHEP::s);
  number("second", CLHEP::second);
  number("sr", CLHEP::sr);
  number("steradian", CLHEP::steradian);
  number("teraelectronvolt", CLHEP::teraelectronvolt);
  number("tesla", CLHEP::tesla);
  number("twopi", CLHEP::twopi);
  number("uCi", CLHEP::uCi);
  number("um", CLHEP::um);
  number("us", CLHEP::us);
  number("volt", CLHEP::volt);
  number("watt", CLHEP::watt);
  number("weber", CLHEP::weber);
  number("year", CLHEP::year);
  number("Avogadro", CLHEP::Avogadro);
  number("Bohr_magneton", CLHEP::Bohr_magneton);
  number("Bohr_radius", CLHEP::Bohr_radius);
  number("STP_Pressure", CLHEP::STP_Pressure);
  number("STP_Temperature", CLHEP::STP_Temperature);
  number("alpha_rcl2", CLHEP::alpha_rcl2);
  number("amu", CLHEP::amu);
  number("amu_c2", CLHEP::amu_c2);
  number("c_light", CLHEP::c_light);
  number("c_squared", CLHEP::c_squared);
  number("classic_electr_radius", CLHEP::classic_electr_radius);
  number("e_squared", CLHEP::e_squared);
  number("electron_Compton_length", CLHEP::electron_Compton_length);
  number("electron_charge", CLHEP::electron_charge);
  number("electron_mass_c2", CLHEP::electron_mass_c2);
  number("elm_coupling", CLHEP::elm_coupling);
  number("epsilon0", CLHEP::epsilon0);
  number("fine_structure_const", CLHEP::fine_structure_const);
  number("h_Planck", CLHEP::h_Planck);
  number("hbar_Planck", CLHEP::hbar_Planck);
  number("hbarc", CLHEP::hbarc);
  number("hbarc_squared", CLHEP::hbarc_squared);
  number("kGasThreshold", CLHEP::kGasThreshold);
  number("k_Boltzmann", CLHEP::k_Boltzmann);
  number("mu0", CLHEP::mu0);
  number("neutron_mass_c2", CLHEP::neutron_mass_c2);
  number("nuclear_magneton", CLHEP::nuclear_magneton);
  number("proton_mass_c2", CLHEP::proton_mass_c2);
  number("twopi_mc2_rcl2", CLHEP::twopi_mc2_rcl2);
  number("universe_mean_density", CLHEP::universe_mean_density);
  // ---- those that Geant4 has at global scope are the same objects
  number("global alpha_rcl2", alpha_rcl2);
  number("global amu", amu);
  number("global amu_c2", amu_c2);
  number("global Avogadro", Avogadro);
  number("global Bohr_radius", Bohr_radius);
  number("global c_light", c_light);
  number("global c_squared", c_squared);
  number("global classic_electr_radius", classic_electr_radius);
  number("global e_squared", e_squared);
  number("global electron_charge", electron_charge);
  number("global electron_Compton_length", electron_Compton_length);
  number("global electron_mass_c2", electron_mass_c2);
  number("global elm_coupling", elm_coupling);
  number("global epsilon0", epsilon0);
  number("global fine_structure_const", fine_structure_const);
  number("global h_Planck", h_Planck);
  number("global halfpi", halfpi);
  number("global hbar_Planck", hbar_Planck);
  number("global hbarc", hbarc);
  number("global hbarc_squared", hbarc_squared);
  number("global k_Boltzmann", k_Boltzmann);
  number("global kGasThreshold", kGasThreshold);
  number("global mu0", mu0);
  number("global neutron_mass_c2", neutron_mass_c2);
  number("global pi", pi);
  number("global pi2", pi2);
  number("global proton_mass_c2", proton_mass_c2);
  number("global STP_Pressure", STP_Pressure);
  number("global STP_Temperature", STP_Temperature);
  number("global twopi", twopi);
  number("global twopi_mc2_rcl2", twopi_mc2_rcl2);
  number("global Bohr_magneton", Bohr_magneton);
  number("global nuclear_magneton", nuclear_magneton);
  number("global universe_mean_density", universe_mean_density);
  {
    using namespace CLHEP;
    number("no ambiguity", mm + MeV + pi + c_light);
  }
  // ---- the state and who is told of it
  auto* const m = G4StateManager::GetStateManager();
  const auto change = [&](G4ApplicationState s) {
    Watcher::seen.clear();
    const G4bool done = m->SetNewState(s);
    print(("state " + m->GetStateString(s) + " " + (done ? "done" : "refused") + ", now " + m->GetStateString(m->GetCurrentState()) + ", before " + m->GetStateString(m->GetPreviousState()) + "; told: " + Watcher::seen).c_str());
  };
  {
    Watcher a("a", false, true), b("b", false, true);
    change(G4State_Init);
    change(G4State_Idle);
    b.answer = false;
    change(G4State_GeomClosed);
    b.answer = true;
    {
      Watcher c("c", false, true);
      change(G4State_GeomClosed);
      b.answer = false;
      change(G4State_Idle);
      b.answer = true;
    }
    change(G4State_Idle);
  }
  change(G4State_Init);
  // One at the bottom has the last word; it is not deleted, since Geant4 would go on asking it.
  auto* const last = new Watcher("last", true, true);
  Watcher first("first", false, false);
  change(G4State_Idle);
  last->answer = false;
  first.answer = true;
  change(G4State_GeomClosed);
  last->answer = true;
  change(G4State_Init);
  // ---- caches
  G4Cache<G4int*> pointer;
  print(pointer.Get() == nullptr ? "an empty cache is null" : "an empty cache is not null");
  G4Cache<G4double> value(2.5);
  value.Put(value.Get() + 1);
  number("cache", value.Get());
  value.Get() = 7;
  number("cache", value.Pop());
  G4VectorCache<G4int> list(3);
  list[1] = 4;
  list.Push_back(9);
  number("vector", list.Size() * 100 + list[1] * 10 + list[2]);
  number("vector, the last", list.Pop_back());
  number("vector, left", list.Size());
  G4MapCache<G4int, G4double> map;
  map.Insert(3, 1.5);
  map[4] = 2.5;
  number("map", map.Get(3) + map[4] * 10 + 100 * map.Has(4) + 1000 * map.Has(5) + 1e4 * map.Size() + 1e5 * (map.Find(9) == map.End()));
  number("map, erased", map.Erase(3));
  number("map, left", map.Size());
  // ---- threads and locks
  number("thread", G4Threading::G4GetThreadId() + 100 * G4Threading::IsWorkerThread() + 1000 * G4Threading::IsMasterThread() + 1e4 * G4Threading::IsMultithreadedApplication() + 1e5 * G4Threading::GetNumberOfRunningWorkerThreads());
  {
    static G4Mutex mutex = G4MUTEX_INITIALIZER;
    G4AutoLock one(&mutex);
    number("locked", one.owns_lock());
    one.unlock();
    G4AutoLock two(&mutex);
    number("locked again", two.owns_lock());
  }
  // ---- the timer
  G4Timer timer;
  number("timer", timer.IsValid());
  timer.Start();
  volatile double x = 1;
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  while (std::chrono::steady_clock::now() < until) { x = x * 1.0000001; }
  timer.Stop();
  number("timer, 0.3 s of work by the clock and by the processor", timer.IsValid() * 100 + (timer.GetRealElapsed() > 0.299 && timer.GetRealElapsed() < 3) * 10 + (timer.GetUserElapsed() + timer.GetSystemElapsed() > 0.02 && timer.GetUserElapsed() < 3));
  // ---- names of physics lists
  G4PhysListFactory lists(0);
  std::string known;
  for (const char* const n : {"QBBC", "QBBC_EMZ", "FTFP_BERT", "FTFP_BERT_HP", "FTFP_BERT_HP_LIV", "Shielding__GS", "QBBC_HP", "", "_EMZ", "qbbc"}) { known += lists.IsReferencePhysList(n) ? "1" : "0"; }
  print(("lists " + known + " " + std::to_string(lists.AvailablePhysLists().size()) + " " + std::to_string(lists.AvailablePhysListsEM().size())).c_str());
  G4DataVector numbers(2, 1.5);
  numbers.insertAt(1, 3.5);
  // ---- G4StatDouble
  {
    G4StatDouble s, few;
    for (int i = 1; i <= 12; ++i) { s.fill(0.1 * i * i, 1. / i); }
    few += 3.25;
    number("stat of one", few.mean() + 10 * few.rms());
    few += 0.7;
    const auto tell = [&](const char* n, G4StatDouble& a) {
      number(n, a.n()); number(n, a.sum_w()); number(n, a.sum_w2()); number(n, a.sum_wx()); number(n, a.sum_wx2());
      number(n, a.mean()); number(n, a.rms()); number(n, a.mean(20.)); number(n, a.rms(20., 40)); number(n, a.mean(0.)); number(n, a.rms(20., 1));
    };
    tell("stat with weights", s);
    s += few;
    tell("stat, two together", s);
    s.scale(2.5);
    s.scale(3.);
    tell("stat, scaled", s);
    s = 0.3;
    tell("stat, of a number again", s);
    G4StatDouble made(4.);
    tell("stat, made of a number", made);
  }
  // ---- G4StatAnalysis
  {
    G4StatAnalysis a, b, none;
    for (int i = 0; i < 12; ++i) { a.Add(i % 3 == 0 ? 0. : 0.1 * i * i, i % 2 == 0 ? 1. : 0.7); }
    b += 3.25;
    const auto tell = [&](const char* n, const G4StatAnalysis& s) {
      number(n, s.GetHits()); number(n, s.GetSum()); number(n, s.GetSum1()); number(n, s.GetSum2()); number(n, s.GetSumSquared()); number(n, s.GetNumZero()); number(n, s.GetNumNonZero());
      number(n, s.GetMean()); number(n, s.GetVariance()); number(n, s.GetStdDev()); number(n, s.GetRelativeError()); number(n, s.GetCoeffVariation()); number(n, s.GetEfficiency());
      number(n, s.GetR2Int()); number(n, s.GetR2Eff()); number(n, G4double(s));
      std::ostringstream os;
      os.precision(9);
      os << s;
      std::string line = os.str();  // all but the figure of merit, which has the time in it
      const std::size_t fom = line.find(" | fom:"), r2 = line.find(" | r2int");
      print((std::string(n) + " " + line.substr(0, fom) + line.substr(r2)).c_str());
    };
    tell("analysis of none", none);
    number("merit of none", none.GetFOM());
    tell("analysis of one", b);
    b.Add(0.7);
    tell("analysis of twelve", a);
    tell("analysis, together", a + b);
    tell("analysis, apart", a - b);
    a.Rescale(2.5);
    a /= 3.;
    tell("analysis, scaled", a);
    a.SetSum1(5); a.SetSum2(7); a.SetHits(9); a.SetZero(2);
    tell("analysis, set", a);
    a.Reset();
    tell("analysis, reset", a);
  }
  // ---- the seed of the engine
  G4Random::setTheSeed(471123);
  number("the seed", G4double(G4Random::getTheSeed()));
  number("data vector", numbers[0] + 10 * numbers[1] + 100 * numbers.size() + 1000 * numbers.contains(3.5) + 1e4 * numbers.contains(2.5));
}
}  // namespace small_classes
