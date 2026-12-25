// G4PhysicsFreeVector: a table of energies and values, as far as the spectra of G4GeneralParticleSource need it, with 11.1.1's searches.
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>
#include "g4/G4Types.hh"

class G4PhysicsFreeVector {
 public:
  explicit G4PhysicsFreeVector(G4bool = false) {}
  G4PhysicsFreeVector(const std::vector<G4double>& energies, const std::vector<G4double>& values, G4bool = false) : bin_(energies), data_(values) {}

  /// Stands in front of an equal energy that is there already.
  void InsertValues(G4double energy, G4double value) {
    const auto at = std::lower_bound(bin_.begin(), bin_.end(), energy) - bin_.begin();
    bin_.insert(bin_.begin() + at, energy);
    data_.insert(data_.begin() + at, value);
  }
  void ScaleVector(G4double factor_e, G4double factor_v) {
    for (G4double& e : bin_) { e *= factor_e; }
    for (G4double& v : data_) { v *= factor_v; }
  }
  std::size_t GetVectorLength() const { return data_.size(); }
  G4double operator()(std::size_t i) const { return data_[i]; }
  G4double operator[](std::size_t i) const { return data_[i]; }
  G4double Energy(std::size_t i) const { return bin_[i]; }
  G4double GetLowEdgeEnergy(std::size_t i) const { return bin_[i]; }
  /// Straight between the points, the end values outside.
  G4double Value(G4double e) const {
    if (data_.empty()) { return 0; }
    if (e <= bin_.front()) { return data_.front(); }
    if (e >= bin_.back()) { return data_.back(); }
    const std::size_t i = std::lower_bound(bin_.begin(), bin_.end(), e) - bin_.begin() - 1;
    const G4double b = (e - bin_[i]) / (bin_[i + 1] - bin_[i]);
    return data_[i] + b * (data_[i + 1] - data_[i]);
  }
  std::size_t FindBin(G4double e) const {
    if (e <= bin_[1]) { return 0; }
    if (e >= bin_.back()) { return bin_.size() - 1; }
    return std::lower_bound(bin_.begin(), bin_.end(), e) - bin_.begin() - 1;
  }
  G4double GetMinEnergy() const { return bin_.empty() ? 0 : bin_.front(); }
  G4double GetMaxEnergy() const { return bin_.empty() ? 0 : bin_.back(); }

  /// The energy of a value, for values that grow with it: a cumulative distribution turned round.
  G4double GetEnergy(G4double value) const {
    if (data_.empty()) { return 0; }
    if (data_.size() == 1 || value <= data_[0]) { return bin_.front(); }
    if (value >= data_.back()) { return bin_.back(); }
    const std::size_t i = std::min<std::size_t>(std::lower_bound(data_.begin(), data_.end(), value) - data_.begin() - 1, data_.size() - 2);
    const G4double del = data_[i + 1] - data_[i];
    return del > 0 ? bin_[i] + (value - data_[i]) * (bin_[i + 1] - bin_[i]) / del : bin_[i];
  }

 private:
  std::vector<G4double> bin_, data_;
};
