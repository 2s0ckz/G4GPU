// G4PhysListFactory: a physics list by its name. QBBC is here; the other names of Geant4 are known and refused.
#pragma once
#include <cstdlib>
#include <vector>

#include "g4/G4Refusal.hh"
#include "g4/QBBC.hh"

class G4PhysListFactory {
 public:
  explicit G4PhysListFactory(G4int verbose = 1) : verbose_(verbose) {}
  void SetVerbose(G4int v) { verbose_ = v; }

  /// Any list but QBBC ends the program: a run with other physics than was asked for would look the same. (Geant4 gives FTFP_BERT, with a warning, for a name that it does not know.)
  G4VModularPhysicsList* GetReferencePhysList(const G4String& name) const {
    if (name == "QBBC" || name == "QBBC_EM0") { return new QBBC(verbose_); }
    g4gpu::g4::Refuse(("the physics list \"" + name + "\"").c_str(), "The physics here is QBBC of Geant4 11.1.1 with its standard electromagnetic part.");
  }
  /// The list named by the variable PHYSLIST, FTFP_BERT without it, as in Geant4.
  G4VModularPhysicsList* ReferencePhysList() const {
    const char* const name = std::getenv("PHYSLIST");
    return GetReferencePhysList(name != nullptr ? name : "FTFP_BERT");
  }
  G4bool IsReferencePhysList(const G4String& name) const {
    std::size_t n = name.size();
    for (const G4String& em : AvailablePhysListsEM()) {
      if (n > 4 && !em.empty() && name.substr(n - 4) == em) {
        n -= 4;
        break;
      }
    }
    for (const G4String& l : AvailablePhysLists()) {
      if (name.substr(0, n) == l) { return true; }
    }
    return false;
  }
  const std::vector<G4String>& AvailablePhysLists() const {
    static const std::vector<G4String> all = {"FTFP_BERT", "FTFP_BERT_TRV", "FTFP_BERT_ATL", "FTFP_BERT_HP", "FTFQGSP_BERT", "FTFP_INCLXX", "FTFP_INCLXX_HP", "FTF_BIC", "LBE", "QBBC", "QGSP_BERT", "QGSP_BERT_HP",
                                              "QGSP_BIC", "QGSP_BIC_HP", "QGSP_BIC_AllHP", "QGSP_FTFP_BERT", "QGSP_INCLXX", "QGSP_INCLXX_HP", "QGS_BIC", "Shielding", "ShieldingLEND", "ShieldingM", "NuBeam"};
    return all;
  }
  const std::vector<G4String>& AvailablePhysListsEM() const {
    static const std::vector<G4String> all = {"", "_EMV", "_EMX", "_EMY", "_EMZ", "_LIV", "_PEN", "__GS", "__SS", "_EM0", "_WVI", "__LE"};
    return all;
  }

 private:
  G4int verbose_;
};
