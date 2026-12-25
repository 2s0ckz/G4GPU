// G4DataVector: a vector of numbers.
#pragma once
#include <vector>

#include "g4/G4Types.hh"

class G4DataVector : public std::vector<G4double> {
 public:
  using std::vector<G4double>::vector;
  void insertAt(std::size_t pos, const G4double& v) { insert(begin() + static_cast<std::ptrdiff_t>(pos), v); }
  G4bool contains(const G4double& v) const {
    for (const G4double x : *this) { if (x == v) { return true; } }
    return false;
  }
};
