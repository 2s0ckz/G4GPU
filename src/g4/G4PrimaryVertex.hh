// G4PrimaryVertex: a place, a time, and the particles that start there.
#pragma once
#include <memory>
#include <utility>
#include <vector>

#include "g4/G4PrimaryParticle.hh"

namespace g4gpu::g4 {
/// A list of objects of which some were made by the user with `new` and given away, as in Geant4, and some are the list's own. Its own are kept when the list is
/// emptied: a run of two million events allocated four times an event before that, a third of the time of B1.
template <typename T>
class Given {
 public:
  Given() = default;
  Given(const Given& o) { *this = o; }
  Given& operator=(const Given& o) {
    if (this == &o) { return *this; }
    Clear();
    for (const T* const p : o.all_) { Next() = *p; }
    return *this;
  }
  Given(Given&&) = default;
  Given& operator=(Given&&) = default;

  void Take(T* p) {
    given_.emplace_back(p);
    all_.push_back(p);
  }
  /// One of its own, as it was left by the last user.
  T& Next() {
    if (used_ == own_.size()) { own_.emplace_back(new T); }
    all_.push_back(own_[used_].get());
    return *own_[used_++];
  }
  void Clear() {
    all_.clear();
    given_.clear();
    used_ = 0;
  }
  G4int Size() const { return static_cast<G4int>(all_.size()); }
  T* At(G4int i) const { return i >= 0 && i < Size() ? all_[static_cast<std::size_t>(i)] : nullptr; }

 private:
  std::vector<T*> all_;
  std::vector<std::unique_ptr<T>> own_, given_;
  std::size_t used_ = 0;
};
}  // namespace g4gpu::g4

/// It owns the particles that it is given, and hands out pointers to them, so that a program can still change them.
class G4PrimaryVertex {
 public:
  G4PrimaryVertex() = default;
  G4PrimaryVertex(const G4ThreeVector& position, G4double t0) : position_(position), t0_(t0) {}
  G4PrimaryVertex(G4double x, G4double y, G4double z, G4double t0) : position_(x, y, z), t0_(t0) {}

  const G4ThreeVector& GetPosition() const { return position_; }
  void SetPosition(const G4ThreeVector& p) { position_ = p; }
  void SetPosition(G4double x, G4double y, G4double z) { position_ = G4ThreeVector(x, y, z); }
  G4double GetX0() const { return position_.x(); }
  G4double GetY0() const { return position_.y(); }
  G4double GetZ0() const { return position_.z(); }
  G4double GetT0() const { return t0_; }
  void SetT0(G4double t) { t0_ = t; }
  G4double GetWeight() const { return weight_; }
  void SetWeight(G4double w) { weight_ = w; }

  void SetPrimary(G4PrimaryParticle* p) {
    if (p != nullptr) { particles_.Take(p); }
  }
  void SetPrimary(const G4PrimaryParticle& p) { particles_.Next() = p; }  // of the port: no `new`
  G4int GetNumberOfParticle() const { return particles_.Size(); }
  /// Null where there is none, as in Geant4.
  G4PrimaryParticle* GetPrimary(G4int i = 0) const { return particles_.At(i); }

  /// Empty again, at another place.
  void ResetForReuse(const G4ThreeVector& position, G4double t0) {
    position_ = position;
    t0_ = t0;
    weight_ = 1;
    particles_.Clear();
  }

 private:
  G4ThreeVector position_;
  G4double t0_ = 0, weight_ = 1;
  g4gpu::g4::Given<G4PrimaryParticle> particles_;
};
