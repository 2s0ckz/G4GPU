// What a program sets and asks of elements and materials, written once for Geant4 (g4_materials.cc, `interface`) and for the port (tests/test_own_materials.cu;
// docs/RISK.md V1212). Everything goes into one text.
inline void put(std::ostream& os, const char* what, std::initializer_list<double> v) {
  os << what;
  char t[40];
  for (double x : v) { std::snprintf(t, sizeof t, " %.12g", x); os << t; }
  os << "\n";
}
inline void ionisation(std::ostream& os, const char* what, const G4Material* m) {
  const auto* i = m->GetIonisation();
  put(os, what, {i->GetMeanExcitationEnergy() / eV, i->GetCdensity(), i->GetX0density(), i->GetX1density(), i->GetAdensity(), i->GetMdensity(), i->GetD0density(),
                 i->GetF1fluct(), i->GetF2fluct(), i->GetEnergy1fluct(), i->GetEnergy2fluct(), i->GetZeffective(), i->GetFermiEnergy(), i->GetInvA23(),
                 i->GetDensityCorrection(0.1), i->GetDensityCorrection(1.), i->GetDensityCorrection(2.5), i->GetDensityCorrection(6.)});
}

inline std::string what_it_says() {
  std::ostringstream os;
  auto* const nist = G4NistManager::Instance();
  const auto water = [](const char* name, const char* formula = "", bool after = false) {
    auto* H = nullptr == G4Element::GetElement("Hydrogen", false) ? new G4Element("Hydrogen", "H", 1., 1.01 * g / mole) : G4Element::GetElement("Hydrogen");
    auto* O = nullptr == G4Element::GetElement("Oxygen", false) ? new G4Element("Oxygen", "O", 8., 16.00 * g / mole) : G4Element::GetElement("Oxygen");
    auto* m = new G4Material(name, 1.000 * g / cm3, 2);
    if (m->GetIonisation() != nullptr) { m = nullptr; }
    m->AddElement(H, 2);
    if (!after) { m->SetChemicalFormula(formula); }
    m->AddElement(O, 1);
    if (after) { m->SetChemicalFormula(formula); }
    return m;
  };
  // The mean excitation energy: derived, by the formula before and after the last element, set, set twice, set to what it is, set to nothing.
  ionisation(os, "water", water("Water"));
  ionisation(os, "formula", water("WaterF", "H_2O"));
  ionisation(os, "formula after", water("WaterA", "H_2O", true));
  ionisation(os, "unknown formula", water("WaterU", "H2O"));
  G4Material* m = water("Water78");
  m->GetIonisation()->SetMeanExcitationEnergy(78.0 * eV); ionisation(os, "78", m);
  m->GetIonisation()->SetMeanExcitationEnergy(60.0 * eV); ionisation(os, "then 60", m);
  m->GetIonisation()->SetMeanExcitationEnergy(0.); ionisation(os, "then 0", m);
  m = water("WaterF78", "H_2O"); m->GetIonisation()->SetMeanExcitationEnergy(78.0 * eV); ionisation(os, "formula and 78", m);
  m->GetIonisation()->SetMeanExcitationEnergy(150.0 * eV); ionisation(os, "over the step at 100 eV", m);
  for (const char* name : {"G4_WATER", "G4_AIR", "G4_Fe", "G4_PLEXIGLASS", "G4_lAr", "G4_He"}) {
    m = nist->FindOrBuildMaterial(name); ionisation(os, name, m);
    m->GetIonisation()->SetMeanExcitationEnergy(1.1 * m->GetIonisation()->GetMeanExcitationEnergy()); ionisation(os, "a tenth more", m);
  }
  m = new G4Material("Silicon", 14., 28.09 * g / mole, 2.33 * g / cm3);
  m->GetIonisation()->SetMeanExcitationEnergy(160 * eV); ionisation(os, "silicon", m);
  m->GetIonisation()->SetDensityEffectParameters(4.5, 3.2, 0.15, 0.2, 2.9, 0.1); ionisation(os, "own density effect", m);
  m->GetIonisation()->SetMeanExcitationEnergy(173 * eV); ionisation(os, "and moved", m);
  m->GetIonisation()->SetBirksConstant(0.126 * mm / MeV); m->GetIonisation()->SetMeanEnergyPerIonPair(3.6 * eV);
  put(os, "birks", {m->GetIonisation()->GetBirksConstant(), m->GetIonisation()->GetMeanEnergyPerIonPair()});

  // Materials by the manager, elements by symbol and by isotopes.
  std::vector<G4String> el = {"C", "H", "O"};
  std::vector<G4int> n = {5, 8, 2};
  m = nist->ConstructNewMaterial("Acrylic", el, n, 1.18 * g / cm3); ionisation(os, "acrylic", m);
  std::vector<G4double> w = {0.6, 0.08, 0.32};
  m = nist->ConstructNewMaterial("ByMass", el, w, 1.2 * g / cm3, true, kStateLiquid); ionisation(os, "by mass", m);
  put(os, "again", {double(nist->ConstructNewMaterial("ByMass", el, w, 9. * g / cm3) == m)});
  m = new G4Material("Brew", 1.3 * g / cm3, 3);
  m->AddElement(nist->FindOrBuildElement("N"), 0.1); m->AddElement(nist->FindOrBuildElement(26), 0.2); m->AddMaterial(nist->FindOrBuildMaterial("G4_WATER"), 0.7);
  auto* U = new G4Element("enriched Uranium", "U", 2);
  U->AddIsotope(new G4Isotope("U5", 92, 235, 235.01 * g / mole), 90. * perCent); U->AddIsotope(new G4Isotope("U8", 92, 238), 10. * perCent);
  os << *nist->FindOrBuildElement("H") << "\n" << nist->FindOrBuildElement("Fe") << "\n" << *U << "\n" << (nist->FindOrBuildElement("no such") == nullptr) << "\n";
  os << nist->FindOrBuildElement(8)->GetName() << " " << nist->FindOrBuildElement("O")->GetName() << " " << (nist->FindOrBuildElement(8) == nist->FindOrBuildElement("O")) << "\n";
  // Air of one's own at 300 K, an ideal gas; then two with a base material, which can be made here and not run with.
  nist->ConstructNewIdealGasMaterial("my air", {"N", "O"}, {8, 2}, true, 300. * kelvin, 0.5 * atmosphere);
  nist->ConstructNewGasMaterial("thin argon", "G4_Ar", 250. * kelvin, 0.1 * atmosphere);
  nist->BuildMaterialWithNewDensity("dense water", "G4_WATER", 1.1 * g / cm3);
  nist->BuildMaterialWithNewDensity("its copy", "dense water");
  os << (nist->ConstructNewGasMaterial("no gas", "G4_WATER", 250. * kelvin, 0.1 * atmosphere) != nullptr);
  for (const char* name : {"my air", "thin argon", "dense water", "its copy"}) {
    const G4Material* const b = G4Material::GetMaterial(name)->GetBaseMaterial();
    os << name << ": " << (b != nullptr ? b->GetName() : "none") << "\n";
  }
  for (const G4Material* q : *G4Material::GetMaterialTable()) {
    os << q->GetIndex() << " " << q->GetName() << " " << q->GetChemicalFormula() << " " << q->GetState();
    put(os, "", {q->GetDensity(), q->GetTemperature(), q->GetPressure(), q->GetRadlen(), q->GetNuclearInterLength(), q->GetElectronDensity(), q->GetTotNbOfAtomsPerVolume(),
                 q->GetTotNbOfElectPerVolume()});
    for (std::size_t i = 0; i < q->GetNumberOfElements(); ++i) {
      const G4Element* e = q->GetElement(static_cast<G4int>(i));
      os << "  " << e->GetName() << " " << e->GetSymbol() << " " << ((*q->GetElementVector())[i] == e) << " " << e->GetNumberOfIsotopes() << " " << e->GetNaturalAbundanceFlag();
      put(os, "", {e->GetZ(), e->GetN(), e->GetA(), e->GetfCoulomb(), e->GetfRadTsai(), q->GetFractionVector()[i], q->GetVecNbOfAtomsPerVolume()[i]});
    }
  }
  put(os, "counts", {double(G4Material::GetNumberOfMaterials()), double(G4Element::GetNumberOfElements())});
  os << (G4Material::GetMaterial("G4_WATER") != nullptr) << (G4Material::GetMaterial("not there", false) != nullptr) << (G4Material::GetMaterial(14., 28.0854 * g / mole, 2.33 * g / cm3) != nullptr)
     << (G4Material::GetMaterial(std::size_t(3), 1.18 * g / cm3) != nullptr) << (nist->FindOrBuildMaterial("G4_nothing") != nullptr) << "\n";
  // All that Geant4 has a name for: the measured stopping powers, and the text.
  for (const G4String& name : nist->GetNistMaterialNames()) { nist->FindOrBuildMaterial(name); }
  const std::vector<std::array<double, 4>> measured = measured_stopping();
  for (std::size_t i = 0; i < measured.size(); ++i) {
    char t[120];  // the tables are single precision
    std::snprintf(t, sizeof t, " protons of 0.1 and 1.5 MeV %.6g %.6g, alphas of 0.1 and 3 MeV %.6g %.6g MeV cm2/g\n", measured[i][0], measured[i][1], measured[i][2], measured[i][3]);
    os << (*G4Material::GetMaterialTable())[i]->GetName() << t;
  }
  os << *G4Material::GetMaterialTable() << *G4Element::GetElementTable();
  return os.str();
}
