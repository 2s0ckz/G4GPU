#pragma once
class G4VUserPhysicsList;
/// QBBC, with @p repair the tables of Geant4 11.1.2 in an 11.1.1 (repair2531.cc). A file of its own because two of
/// the programs here open the private members of the headers it needs.
G4VUserPhysicsList* make_qbbc(bool repair);
