// What G4UImanager::ApplyCommand returns for a command of the user's own: one of these, plus the number of the parameter.
#pragma once

enum G4UIcommandStatus {
  fCommandSucceeded = 0,
  fCommandNotFound = 100,
  fIllegalApplicationState = 200,
  fParameterOutOfRange = 300,
  fParameterUnreadable = 400,
  fParameterOutOfCandidates = 500,
  fAliasNotFound = 600
};
