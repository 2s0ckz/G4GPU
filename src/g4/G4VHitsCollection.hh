#pragma once
#error "G4VHitsCollection is refused: there are no hits of a program's own, because the steps are on the card. Score with a G4MultiFunctionalDetector and G4PSEnergyDeposit or G4PSDoseDeposit, or write the scorer as a G4VUserDeviceSteppingAction, which sees each step on the card."
