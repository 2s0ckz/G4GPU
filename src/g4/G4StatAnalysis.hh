// The mean and scatter of numbers, and how good a run is at them, step for step as Geant4 11.1.1's G4StatAnalysis. Its square of a weighted number has the weight once.
#pragma once
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

#include "g4/G4Timer.hh"
#include "g4/globals.hh"

class G4StatAnalysis {
 public:
  void Add(const G4double& x, const G4double& weight = 1.0) {
    hits_ += 1;
    sum1_ += x * weight;
    sum2_ += x * x * weight;
    if (std::fabs(x * weight) < std::fabs(GetMean() * std::numeric_limits<double>::epsilon())) { zero_ += 1; }
  }
  void Rescale(const G4double& f) { sum1_ *= f; sum2_ *= f * f; }
  void Reset() { sum1_ = sum2_ = 0; hits_ = zero_ = 0; }

  G4double GetMean() const { return hits_ > 0 ? sum1_ / hits_ : 0.; }
  const G4double& GetSum() const { return sum1_; }
  const G4double& GetSumSquared() const { return sum2_; }
  const G4double& GetSum1() const { return sum1_; }
  const G4double& GetSum2() const { return sum2_; }
  const G4int& GetHits() const { return hits_; }
  G4int GetNumNonZero() const { return hits_ - zero_; }
  G4int GetNumZero() const { return zero_; }
  void SetSum(const G4double& x) { sum1_ = x; }
  void SetSumSquared(const G4double& x) { sum2_ = x; }
  void SetSum1(const G4double& x) { sum1_ = x; }
  void SetSum2(const G4double& x) { sum2_ = x; }
  void SetHits(const G4int& n) { hits_ = n; }
  void SetZero(const G4int& n) { zero_ = n; }

  G4double GetVariance() const { return hits_ > 1 ? (sum2_ - std::pow(sum1_, 2.0) / hits_) / (hits_ - 1.0) : 0.; }
  G4double GetStdDev() const { return std::sqrt(std::fabs(GetVariance())); }
  G4double GetRelativeError() const {
    if (std::fabs(GetMean()) > 0 && hits_ > 0) { return GetStdDev() / GetMean() / std::sqrt(static_cast<G4double>(hits_)); }
    return hits_ > 0 ? 1. : 0.;
  }
  G4double GetCoeffVariation() const {
    const G4double n = hits_;
    return hits_ > 1 ? std::sqrt((n / (n - 1.0)) * ((sum2_ / (sum1_ * sum1_)) - (1.0 / n))) : 0.;
  }
  G4double GetEfficiency() const {
    const G4double n = hits_, filled = hits_ - zero_;
    return hits_ > 0 ? filled / n : 0.;
  }
  G4double GetR2Int() const {
    const G4double n = hits_;
    return hits_ > 0 ? (sum2_ / (sum1_ * sum1_)) - 1.0 / (GetEfficiency() * n) : 0.;
  }
  G4double GetR2Eff() const {
    const G4double n = hits_;
    return hits_ > 0 ? (1.0 - GetEfficiency()) / (GetEfficiency() * n) : 0.;
  }
  /// One over the square of the relative error and the time of the processor since the run began. The card's time is not in it, so it compares nothing with Geant4.
  G4double GetFOM() const {
    const G4double t = GetCpuTime(), e = GetRelativeError();
    return std::fabs(e) > 0.0 && t > 0.0 ? 1.0 / (e * e) / t : (hits_ > 0 ? 1.0 : 0.0);
  }
  G4double GetCpuTime() const { return G4Timer::ProcessorSeconds() - Clock(); }
  /// A new G4Run does this.
  static void ResetCpuClock() { Clock() = G4Timer::ProcessorSeconds(); }

  operator G4double() const { return sum1_; }
  G4StatAnalysis& operator+=(const G4double& x) { Add(x); return *this; }
  G4StatAnalysis& operator/=(const G4double& x) { sum1_ /= x; sum2_ /= x * x; return *this; }
  G4StatAnalysis& operator+=(const G4StatAnalysis& o) { hits_ += o.hits_; sum1_ += o.sum1_; sum2_ += o.sum2_; zero_ += o.zero_; return *this; }
  G4StatAnalysis& operator-=(const G4StatAnalysis& o) { hits_ -= o.hits_; sum1_ -= o.sum1_; sum2_ -= o.sum2_; zero_ -= o.zero_; return *this; }
  friend const G4StatAnalysis operator+(const G4StatAnalysis& a, const G4StatAnalysis& b) { return G4StatAnalysis(a) += b; }
  friend const G4StatAnalysis operator-(const G4StatAnalysis& a, const G4StatAnalysis& b) { return G4StatAnalysis(a) -= b; }

  void PrintInfo(std::ostream& os, const std::string& tab = "") const {
    std::stringstream s;
    s << tab << std::setprecision(static_cast<G4int>(os.precision())) << sum1_ << " [sigma: " << GetStdDev() << " | error: " << GetRelativeError() << " | coeff: " << GetCoeffVariation()
      << " | eff: " << GetEfficiency() << " | fom: " << GetFOM() << " | r2int: " << GetR2Int() << " | r2eff: " << GetR2Eff() << " | hits: " << hits_ << " ]";
    os << s.str();
  }
  friend std::ostream& operator<<(std::ostream& os, const G4StatAnalysis& a) { a.PrintInfo(os); return os; }

 private:
  static G4double& Clock() { static G4double since = G4Timer::ProcessorSeconds(); return since; }
  G4double sum1_ = 0, sum2_ = 0;
  G4int hits_ = 0, zero_ = 0;
};
