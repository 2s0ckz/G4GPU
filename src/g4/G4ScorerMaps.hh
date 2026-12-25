// The maps of one event, made of the energies that the card has for each slot, when the program asks for them.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "g4/G4HCofThisEvent.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4VTHitsMap.hh"

namespace g4gpu::g4 {

class ScorerMaps final : public EventCollections {
 public:
  explicit ScorerMaps(G4int capacity) : capacity_(capacity) {}

  /// Why a scorer cannot have a map, or nothing.
  static std::string WhyNot(const G4VPrimitiveScorer* ps) {
    const std::string name = "the map of scorer \"" + ps->GetName() + "\"";
    if (ps->IsPerVoxel()) { return name + ": the cells of a G4PSEnergyDeposit3D are kept for the run and not for each event (its member `cells`, after the run)"; }
    if (ps->IsFiltered()) { return name + ": its Accept is asked about whole events, and Geant4's filter about steps"; }
    if (ps->GetQuantity() != G4ScoreQuantity::kEnergyDeposit && ps->GetQuantity() != G4ScoreQuantity::kDoseDeposit) { return name + ": only energy and dose are kept"; }
    if (ps->GetDepth() < 0) { return name + ": its depth is negative"; }
    return {};
  }

  /// @param numbers  the copy numbers of the volume, its mother and so on
  /// @param mass     density times volume of one copy, for the dose
  void Slot(int slot, const std::vector<G4int>& numbers, G4double mass) {
    if (slots_.size() <= static_cast<std::size_t>(slot)) { slots_.resize(static_cast<std::size_t>(slot) + 1); }
    slots_[static_cast<std::size_t>(slot)] = {numbers, mass};
  }
  void Scorer(const G4VPrimitiveScorer* ps, const std::vector<int>& from, std::string why_not) {
    const G4MultiFunctionalDetector* const det = ps->GetMultiFunctionalDetector();
    if (det == nullptr) { return; }
    const G4int id = G4SDManager::GetSDMpointer()->GetHCtable()->GetCollectionID(G4String(det->GetName() + "/" + ps->GetName()));
    for (One& o : scorers_) {
      if (o.id == id) { o.why_not = "the map of \"" + det->GetName() + "/" + ps->GetName() + "\": two scorers have this name, and Geant4 keeps only the map of one of them"; return; }
    }
    One o{id, det->GetName(), ps->GetName(), ps->GetQuantity() == G4ScoreQuantity::kDoseDeposit, {}, std::move(why_not)};
    for (const int slot : from) {
      const Copy* const c = static_cast<std::size_t>(slot) < slots_.size() ? &slots_[static_cast<std::size_t>(slot)] : nullptr;
      if (c == nullptr || !o.why_not.empty() || static_cast<std::size_t>(ps->GetDepth()) >= c->numbers.size()) { continue; }  // the last: a slot that no volume feeds
      o.parts.push_back({slot, c->numbers[static_cast<std::size_t>(ps->GetDepth())], c->mass});
    }
    scorers_.push_back(std::move(o));
  }

  /// The event is over: its energies in MeV, without and with the weights of the primaries. They have to stay until Forget().
  void Hits(const double* slots, const double* weighted) {
    energy_ = slots;
    weighted_ = weighted;
    if (event_ != nullptr) { Fill(); }  // the program has the pointer from BeginOfEventAction
  }
  void Forget() { event_.reset(); energy_ = weighted_ = nullptr; }

  G4HCofThisEvent* Get() override {
    if (event_ == nullptr) {
      event_.reset(new G4HCofThisEvent(capacity_));
      for (const One& o : scorers_) {
        if (o.why_not.empty()) { event_->AddHitsCollection(o.id, new G4THitsMap<G4double>(o.detector, o.name)); } else { event_->NotThisOne(o.id, o.why_not); }
      }
      if (energy_ != nullptr) { Fill(); }
    }
    return event_.get();
  }

 private:
  struct Copy { std::vector<G4int> numbers; G4double mass = 0; };
  struct Part { int slot; G4int key; G4double mass; };
  struct One { G4int id; G4String detector, name; G4bool dose; std::vector<Part> parts; std::string why_not; };
  void Fill() {
    for (const One& o : scorers_) {
      if (!o.why_not.empty()) { continue; }
      const auto* const map = static_cast<G4THitsMap<G4double>*>(event_->GetHC(o.id));
      for (const Part& p : o.parts) {
        if (energy_[p.slot] == 0) { continue; }  // Geant4 makes no entry of nothing
        G4double value = weighted_[p.slot] * MeV;
        if (o.dose) { value /= p.mass; }
        map->add(p.key, value);
      }
    }
  }

  G4int capacity_;
  std::vector<Copy> slots_;
  std::vector<One> scorers_;
  std::unique_ptr<G4HCofThisEvent> event_;
  const double *energy_ = nullptr, *weighted_ = nullptr;
};

}  // namespace g4gpu::g4
