// The map classes of G4THitsMap.hh, without the note that the program reads maps: numbers by a key. A scorer's map of one event (G4Event::GetHCofThisEvent) has the copy number as the key; a program makes others itself, to
// add up those of a run.
//
// Geant4 has the member functions once for each kind of map; here each is there once and asks what kind it is. What they do is the same, and so are two traps: set() with a
// pointer for a key that is not there writes through end(), and is refused here; and set() with a value of another type ADDS.
#pragma once
#include <map>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include "g4/G4Exception.hh"
#include "g4/G4HCofThisEvent.hh"
#include "g4/G4VHitsCollection.hh"
#include "g4/G4ios.hh"

namespace g4gpu::g4 {
template <typename M>
struct SeveralOfAKey : std::false_type {};
template <typename... A>
struct SeveralOfAKey<std::multimap<A...>> : std::true_type {};
template <typename... A>
struct SeveralOfAKey<std::unordered_multimap<A...>> : std::true_type {};
}  // namespace g4gpu::g4

template <typename T, typename Map_t = std::map<G4int, T*>>
class G4VTHitsMap : public G4HitsCollection {
  static constexpr G4bool kMulti = g4gpu::g4::SeveralOfAKey<Map_t>::value;

 public:
  using this_type = G4VTHitsMap<T, Map_t>;
  using value_type = T;
  using map_type = Map_t;
  using iterator = typename map_type::iterator;
  using const_iterator = typename map_type::const_iterator;

  G4VTHitsMap() { theCollection = new Map_t; }
  G4VTHitsMap(const G4String& detector, const G4String& collection) : G4HitsCollection(detector, collection) { theCollection = new Map_t; }
  ~G4VTHitsMap() override { clear(); delete GetMap(); }
  /// With numbers of its own. Geant4's copy has the same map as the original, and both delete it.
  G4VTHitsMap(const G4VTHitsMap& o) : G4HitsCollection(o) {
    theCollection = new Map_t;
    for (const auto& e : *o.GetMap()) { GetMap()->insert({e.first, new T(*e.second)}); }
  }
  G4VTHitsMap& operator=(const G4VTHitsMap&) = delete;
  G4bool operator==(const this_type& o) const { return collectionName == o.collectionName; }

  template <typename U, typename MapU_t>
  this_type& operator+=(const G4VTHitsMap<U, MapU_t>& right) const {
    for (const auto& e : *right.GetMap()) { add(e.first, *e.second); }
    return const_cast<this_type&>(*this);
  }

  Map_t* GetMap() const { return static_cast<Map_t*>(theCollection); }
  Map_t* GetContainer() const { return GetMap(); }
  std::size_t entries() const { return GetMap()->size(); }
  std::size_t size() const { return GetMap()->size(); }
  std::size_t GetSize() const override { return GetMap()->size(); }
  G4VHit* GetHit(std::size_t) const override { return nullptr; }

  iterator begin() { return GetMap()->begin(); }
  iterator end() { return GetMap()->end(); }
  const_iterator begin() const { return GetMap()->begin(); }
  const_iterator end() const { return GetMap()->end(); }
  const_iterator cbegin() const { return GetMap()->cbegin(); }
  const_iterator cend() const { return GetMap()->cend(); }

  std::size_t GetIndex(iterator i) { return static_cast<std::size_t>(i->first); }
  std::size_t GetIndex(const_iterator i) const { return static_cast<std::size_t>(i->first); }
  /// The first of a key, null if there is none.
  T* GetObject(G4int key) const { const auto i = GetMap()->find(key); return i != GetMap()->end() ? i->second : nullptr; }
  T* GetObject(iterator i) const { return i->second; }
  const T* GetObject(const_iterator i) const { return i->second; }
  /// The last of a key, null if there is none.
  T* operator[](G4int key) const {
    auto i = GetMap()->find(key);
    if (i == GetMap()->end()) { return nullptr; }
    if constexpr (kMulti) {
      static G4bool said = false;
      if (!said) { said = true; G4Exception("G4THitsMap operator[]", "calling [] on multimap", JustWarning, "Returning the last matching entry"); }
      for (std::size_t n = GetMap()->count(key); n > 1; --n) { ++i; }
    }
    return i->second;
  }

  template <typename U>
  std::size_t add(const G4int& key, U*& hit) const {
    if constexpr (kMulti && std::is_same_v<U, T>) { GetMap()->insert({key, hit}); return size(); } else { return add(key, *hit); }
  }
  template <typename U, std::enable_if_t<!std::is_pointer_v<U>, int> = 0>
  std::size_t add(const G4int& key, U& hit) const {
    const auto i = kMulti ? GetMap()->end() : GetMap()->find(key);
    if (i != GetMap()->end()) { *i->second += hit; return size(); }
    if constexpr (std::is_same_v<U, T>) {
      GetMap()->insert({key, new T(hit)});
    } else {
      T* const t = Empty();
      *t += hit;
      GetMap()->insert({key, t});
    }
    return size();
  }

  template <typename U>
  std::size_t set(const G4int& key, U*& hit) const {
    const auto i = GetMap()->find(key);
    if constexpr (kMulti) {
      if (i == GetMap()->end()) { NoSuchKey(); }
      if constexpr (std::is_same_v<U, T>) { GetMap()->insert({key, hit}); } else { T* const t = Empty(); *t += *hit; GetMap()->insert({key, t}); }
    } else if constexpr (std::is_same_v<U, T>) {
      if (i == GetMap()->end()) { NoSuchKey(); }
      delete i->second;
      i->second = hit;
    } else {
      return add(key, *hit);
    }
    return size();
  }
  template <typename U, std::enable_if_t<!std::is_pointer_v<U>, int> = 0>
  std::size_t set(const G4int& key, U& hit) const {
    const auto i = GetMap()->find(key);
    if constexpr (std::is_same_v<U, T>) {
      if (i != GetMap()->end()) { *i->second = hit; } else { GetMap()->insert({key, new T(hit)}); }
    } else if constexpr (kMulti) {
      T* const t = Empty();
      *t += hit;
      if (i != GetMap()->end()) { *i->second = *t; delete t; } else { GetMap()->insert({key, t}); }
    } else {
      return add(key, hit);
    }
    return size();
  }

  void clear() {
    for (const auto& e : *GetMap()) { delete e.second; }
    GetMap()->clear();
  }
  void DrawAllHits() override {}
  void PrintAllHits() override { G4cout << "G4THitsMap " << SDname << " / " << collectionName << " --- " << entries() << " entries" << G4endl; }

 private:
  /// Zero for a number. Another type starts as its own constructor has it, so that a G4StatDouble has not counted an entry.
  static T* Empty() { if constexpr (std::is_fundamental_v<T>) { return new T(0); } else { return new T(); } }
  [[noreturn]] static void NoSuchKey() {
    g4gpu::g4::Refuse("G4THitsMap::set with a pointer, for a key that is not in the map", "Geant4 writes outside the map there. Use add, or set with a value.");
  }
};

template <typename T>
class G4THitsMap : public G4VTHitsMap<T, std::map<G4int, T*>> {
 public:
  using G4VTHitsMap<T, std::map<G4int, T*>>::G4VTHitsMap;
};
template <typename T>
class G4THitsMultiMap : public G4VTHitsMap<T, std::multimap<G4int, T*>> {
 public:
  using G4VTHitsMap<T, std::multimap<G4int, T*>>::G4VTHitsMap;
};
template <typename T>
class G4THitsUnorderedMap : public G4VTHitsMap<T, std::unordered_map<G4int, T*>> {
 public:
  using G4VTHitsMap<T, std::unordered_map<G4int, T*>>::G4VTHitsMap;
};
template <typename T>
class G4THitsUnorderedMultiMap : public G4VTHitsMap<T, std::unordered_multimap<G4int, T*>> {
 public:
  using G4VTHitsMap<T, std::unordered_multimap<G4int, T*>>::G4VTHitsMap;
};
