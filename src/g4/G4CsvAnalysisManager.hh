// The analysis manager that writes csv files whatever the ending of the file's name. See G4VAnalysisManager.hh. Its ntuples cannot be taken out (GetNtuple of Geant4).
#pragma once
#include "g4/G4ToolsAnalysisManager.hh"

class G4CsvAnalysisManager : public G4ToolsAnalysisManager {
 public:
  ~G4CsvAnalysisManager() override { One<G4CsvAnalysisManager>::p = nullptr; }
  static G4CsvAnalysisManager* Instance() { return One<G4CsvAnalysisManager>::Get(); }
  static G4bool IsInstance() { return One<G4CsvAnalysisManager>::p != nullptr; }

  /// The header of an ntuple's file: its columns behind #, or the title and one line of names. For the ntuples that are finished between this call and the next OpenFile(),
  /// which goes back to the first. (11.1.1 crashes when no file was opened before.)
  void SetIsCommentedHeader(G4bool on) { ntuples_.SetIsCommentedHeader(on); }
  void SetIsHippoHeader(G4bool on) { ntuples_.SetIsHippoHeader(on); }

 private:
  friend struct One<G4CsvAnalysisManager>;
  G4CsvAnalysisManager() : G4ToolsAnalysisManager("Csv") {}
};
