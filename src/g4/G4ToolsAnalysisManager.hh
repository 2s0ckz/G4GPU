// The analysis manager with its histograms at hand. See G4VAnalysisManager.hh.
#pragma once
#include "g4/G4VAnalysisManager.hh"

class G4ToolsAnalysisManager : public G4VAnalysisManager {
 public:
  ~G4ToolsAnalysisManager() override { instance_ = nullptr; }
  static G4ToolsAnalysisManager* Instance() { return instance_; }
  static G4bool IsInstance() { return instance_ != nullptr; }

#define G4GPU_OF_KIND(K, m, T)                                                                                                           \
  tools::histo::T* Get##K(G4int id, G4bool warn = true, G4bool only_if_active = true) const { return m.GetT(id, warn, only_if_active); } \
  std::vector<tools::histo::T*>::iterator Begin##K() { return m.Pointers().begin(); }                                                    \
  std::vector<tools::histo::T*>::iterator End##K() { return m.Pointers().end(); }                                                        \
  std::vector<tools::histo::T*>::const_iterator BeginConst##K() const { return m.Pointers().begin(); }                                   \
  std::vector<tools::histo::T*>::const_iterator EndConst##K() const { return m.Pointers().end(); }
  G4GPU_OF_KIND(H1, h1_, h1d)
  G4GPU_OF_KIND(H2, h2_, h2d)
  G4GPU_OF_KIND(H3, h3_, h3d)
  G4GPU_OF_KIND(P1, p1_, p1d)
  G4GPU_OF_KIND(P2, p2_, p2d)
#undef G4GPU_OF_KIND

 protected:
  explicit G4ToolsAnalysisManager(const G4String& type) : G4VAnalysisManager(type) { instance_ = this; }

  /// The one manager of a class. It goes at the end of the program, which closes its files, or before it when the program deletes it itself.
  template <typename M>
  struct One {
    inline static M* p = nullptr;
    struct AtExit {
      ~AtExit() { delete p; }
    };
    static M* Get() {
      static AtExit at_exit;
      if (p == nullptr) { p = new M; }
      return p;
    }
  };

 private:
  inline static G4ToolsAnalysisManager* instance_ = nullptr;
};
