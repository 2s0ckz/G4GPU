// G4Cache, G4VectorCache, G4MapCache: a value for each thread. One thread runs a program here (G4RunManager works in sequence, as Geant4's serial one does),
// so there is one value.
#pragma once
#include <map>
#include <utility>
#include <vector>

#include "g4/G4Types.hh"

template <typename T>
class G4Cache {
 public:
  using value_type = T;
  G4Cache() = default;
  G4Cache(const T& v) : value_(v) {}
  virtual ~G4Cache() = default;
  T& Get() const { return value_; }
  void Put(const T& v) const { value_ = v; }
  T Pop() { return value_; }

 private:
  mutable T value_{};
};

template <typename T>
class G4VectorCache : public G4Cache<std::vector<T>> {
 public:
  using vector_type = std::vector<T>;
  G4VectorCache() = default;
  explicit G4VectorCache(G4int n) : G4Cache<vector_type>(vector_type(static_cast<std::size_t>(n))) {}
  G4VectorCache(G4int n, T* from) : G4Cache<vector_type>(vector_type(from, from + n)) {}
  void Push_back(const T& v) { this->Get().push_back(v); }
  T Pop_back() {
    T last = this->Get().back();
    this->Get().pop_back();
    return last;
  }
  T& operator[](const G4int& i) { return this->Get()[static_cast<std::size_t>(i)]; }
  typename vector_type::iterator Begin() { return this->Get().begin(); }
  typename vector_type::iterator End() { return this->Get().end(); }
  void Clear() { this->Get().clear(); }
  std::size_t Size() { return this->Get().size(); }
};

template <typename K, typename T>
class G4MapCache : public G4Cache<std::map<K, T>> {
 public:
  using map_type = std::map<K, T>;
  G4bool Has(const K& k) { return Get_().count(k) != 0; }
  std::pair<typename map_type::iterator, G4bool> Insert(const K& k, const T& v) { return Get_().insert({k, v}); }
  typename map_type::iterator Begin() { return Get_().begin(); }
  typename map_type::iterator End() { return Get_().end(); }
  typename map_type::iterator Find(const K& k) { return Get_().find(k); }
  T& Get(const K& k) { return Get_().find(k)->second; }
  std::size_t Erase(const K& k) { return Get_().erase(k); }
  T& operator[](const K& k) { return Get_()[k]; }
  std::size_t Size() { return Get_().size(); }

 private:
  map_type& Get_() const { return G4Cache<map_type>::Get(); }
};
