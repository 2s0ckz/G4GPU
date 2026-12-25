#pragma once
// Splitting, killing and forcing by weight within a run. See G4RunManager::EventBook for what would have to change (docs/RISK.md V1202).
#error "G4GenericBiasingPhysics is refused: here a track has the weight of its primary to its end, and the scorers rely on that. Bias the source instead (/gps/hist/type biasx ..., /gps/ene/biasAlpha)."
