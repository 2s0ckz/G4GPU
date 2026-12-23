// The scheduler's rules, on the host: no GPU, no Geant4, no kernel (docs/RISK.md V1000).
//
// Every rule here is also run with itself switched off, and the run must then FAIL: a rule whose
// removal nothing notices is either not needed or not tested.
#include <cstdio>
#include <string>

#include "host/seats.hh"

namespace {
int g_fails = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::printf("  FAIL: %s\n", what);
    ++g_fails;
  }
}

/// C7 by hand: one event whose tracks leave by every way out there is, and the sums still agree.
void LedgerCloses() {
  using namespace g4gpu::seats;
  Ledger l;
  l.events_opened = l.events_closed = 1;
  l.refused_at_submit = 1;       // a species submit() will not take: never came in
  l.submitted = 3;               // A, B, C
  l.born = 1;                    // A's step makes a child the engine cannot step
  l.refused_at_birth = 1;
  Check(!l.closes(), "a ledger with three tracks still alive does not close");
  // A reacts on the host, survives, and makes two products; one is a neutrino.
  Ledger::Queue& q = l.queue[static_cast<int>(Work::kBertini)];
  q.filed = 3;
  q.by_host = 1;
  l.born += 2;
  l.carried = 1;
  // B's process declines: nothing but the queue's own lines move.
  ++q.by_host;
  ++q.no_reaction;
  // C's server fails, and the run was told to go on.
  ++q.by_host;
  ++q.failed;
  q.failed_mev = 12;
  // A ends, B leaves the world, the product is taken away in a branch.
  l.ended = 1;
  l.left[static_cast<int>(Left::kWorldBoundary)] = 1;
  l.branched = 1;
  Check(l.closes(), "every way in and out counted once: the ledger closes");

  // Each line that leaves the sum opens it again.
  Ledger m = l;
  m.refused_at_birth = 0;
  Check(!m.closes(), "a track refused at birth must be in the sum");
  m = l;
  m.carried = 0;
  Check(!m.closes(), "a booked neutrino must be in the sum");
  m = l;
  m.queue[static_cast<int>(Work::kBertini)].failed = 0;
  Check(!m.closes(), "a failed reaction's projectile must be in the sum");
  m = l;
  m.refused_at_submit = 5;
  Check(m.closes(), "a track refused by submit never came in and must stay out of the sum");
  m = l;
  m.queue[static_cast<int>(Work::kBertini)].by_host = 2;
  Check(!m.closes(), "a filed request with no server must open the ledger");
  m = l;
  m.events_closed = 0;
  Check(!m.closes(), "an event left open must open the ledger");

  // The dropped reactions are printed, and with the switch on they are printed even at zero.
  auto text = [](const Ledger& x, bool on) {
    Config c;
    c.refuse_failed_reactions = on;
    return ledger_text(x, c);
  };
  auto has = [](const std::string& s, const char* what) { return s.find(what) != std::string::npos; };
  Check(!Config{}.refuse_failed_reactions, "dropping failed reactions is off by default");
  Check(has(text(l, false), "SERVER FAILED: 1, with 12 MeV"),
        "a dropped reaction is printed with its energy");
  Check(has(text(Ledger{}, true), "SERVER FAILED: 0, with 0 MeV"),
        "a run that allowed drops says so when there were none");
  Check(!has(text(Ledger{}, false), "SERVER FAILED"),
        "a run that did not allow them prints no such line");
}
}  // namespace

int main() {
  LedgerCloses();
  std::printf("test_seats: %s\n", g_fails == 0 ? "all passed" : "FAILED");
  return g_fails == 0 ? 0 : 1;
}
