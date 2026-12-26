#pragma once
class G4VUserPhysicsList;
/// QBBC, with @p repair the tables of Geant4 11.1.2 in an 11.1.1 (repair2531.cc). With @p step_range the energy loss of all muons, hadrons and ions has 50 points per
/// decade and the long rule above 1e-6 of the energy (docs/G4_FINDINGS.md no. 27, docs/RISK.md V1245). A file of its own because two of
/// the programs here open the private members of the headers it needs.
G4VUserPhysicsList* make_qbbc(bool repair, bool step_range = false);
/// After the first run: the delta rays' rate of every muon, hadron and ion from a table of 50 points per decade, all other rates as they are. Geant4 has no setter of a process for it;
/// /process/em/binsPerDecade refines all tables. This asks G4LossTableManager's two calls again for the ionisations alone. One thread.
void refine_delta_rates();
