// The seat scheduler as a service against the engine's own event loop: the same primaries, handed in by
// four threads that keep many events open, must give every event the same dose (docs/RISK.md V1004). A
// photon beam and an electron beam in B1's phantom, below the energies of the nuclear reactions.
//
//   test_seat_service [events]        G4GPU_SEATS_GRANT=1 and G4GPU_SEAT_FRACTION reach it as they reach B1
//
// `-host` instead: electrons above 4 MeV belong to the host, so each of the 8 MeV ones is handed out at birth, slowed
// down there and given back. Every one must make the trip and the ledger must close.
//
// Anti-vacuity: `-wrong` submits one event with another event's number, and `-parent-step` lets the newborns of
// the third row start at the step number they carry. Both must be reported.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <thread>
#include <vector>

#include "g4/G4RunManager.hh"
#include "host/seats.hh"
#include "scenes/scene_registry.hh"

using namespace g4gpu;
namespace seats = g4gpu::seats;

namespace {

struct Keep final : host::EventSink {
  std::vector<double> dose;
  int scorers = 0;
  void Event(int, const double* s, int n) override {
    scorers = n;
    dose.insert(dose.end(), s, s + n);
  }
};

struct Beam {
  const char* name;
  ParticleType type;
  int pdg;
  double mev;
};

seats::Track Submitted(const Primary<double>& p, int pdg, int serial) {
  seats::Track t;
  t.pdg = pdg;
  t.ekin = p.ekin;
  t.pos[0] = p.pos.x;  t.pos[1] = p.pos.y;  t.pos[2] = p.pos.z;
  t.dir[0] = p.dir.x;  t.dir[1] = p.dir.y;  t.dir[2] = p.dir.z;
  t.serial = static_cast<std::uint64_t>(serial);
  t.user = static_cast<std::uint64_t>(serial) + 7;
  return t;
}

/// One thread: `open` events in flight, the run's events `me`, `me + of`, ...
void Serve(seats::Service& s, const std::vector<Primary<double>>& prim, int pdg, int me, int of, int open,
           bool hits, int keyed, unsigned int seed, const std::vector<int>& scorer_of, int scorers, int swapped,
           std::vector<double>* dose,
           std::vector<int>* bad_marks, std::atomic<long long>* trips) {
  const int n = static_cast<int>(prim.size());
  const seats::Consumer c = s.attach(trips != nullptr ? seats::bit(seats::Work::kHostTrack) : 0u, seats::Order{});
  std::vector<seats::Track> away(256);
  std::vector<seats::EventSlot> mine;
  std::vector<int> number;
  int next = me;
  std::vector<seats::Hit> h(4096);
  while (next < n || !mine.empty()) {
    while (next < n && static_cast<int>(mine.size()) < open) {
      seats::EventSlot e;
      if (s.open_event(static_cast<std::uint64_t>(next), &e) != seats::Answer::kOk) { break; }
      seats::Track t = Submitted(prim[static_cast<std::size_t>(next)], pdg, next);
      if (next == swapped) { t.serial = static_cast<std::uint64_t>(next) ^ 1u; }
      if (keyed > 0) {  // the same key said outright, by a newborn that carries its parent's step number
        t.key = primary_rng_key(static_cast<std::uint32_t>(next));
        t.step = 5;
        t.has_state = (keyed == 2);  // what reading `step` without asking would do: must be caught
      }
      int taken = 0;
      const char* why = "";
      seats::Answer a;
      while ((a = s.submit(e, &t, 1, &taken, &why)) == seats::Answer::kNoRoomNow) {
        seats::WaitFor w;
        w.room = true;
        w.event = e;
        s.wait(c, w);
      }
      if (a != seats::Answer::kOk) {
        std::printf("submit: %s\n", a == seats::Answer::kRefused ? why : s.stop_reason().text);
        std::exit(1);
      }
      s.no_more_tracks(e);
      mine.push_back(e);
      number.push_back(next);
      next += of;
    }
    bool any = false;
    for (std::size_t i = 0; trips != nullptr && i < mine.size(); ++i) {
      seats::Branch b;
      while (s.take_branch(c, mine[i], false, away.data(), static_cast<int>(away.size()), &b) == seats::Answer::kOk) {
        for (int k = 0; k < b.n; ++k) { away[static_cast<std::size_t>(k)].ekin *= 0.5; }
        seats::BranchResult r;
        r.id = b.id;
        r.back = away.data();
        r.n_back = b.n;
        s.give_branch(c, r);
        *trips += b.n;
        any = true;
      }
    }
    for (std::size_t i = 0; i < mine.size();) {
      seats::EventDone d;
      double* row = dose->data() + static_cast<std::size_t>(number[i]) * scorers;
      if (hits) {
        int got = 0;
        while (s.drain_hits(mine[i], h.data(), static_cast<int>(h.size()), &got) == seats::Answer::kOk && got > 0) {
          for (int k = 0; k < got; ++k) {
            const int sc = h[k].volume >= 0 ? scorer_of[static_cast<std::size_t>(h[k].volume)] : -1;
            if (sc >= 0) { row[sc] += h[k].edep; }
            if (h[k].track_user != static_cast<std::uint64_t>(number[i]) + 7) { ++(*bad_marks)[static_cast<std::size_t>(me)]; }
          }
          any = true;
        }
      }
      const seats::Answer a = s.event_done(mine[i], &d);
      if (a == seats::Answer::kFinished) {
        std::printf("stopped: %s\n", s.stop_reason().text);
        std::exit(1);
      }
      if (a != seats::Answer::kOk) {
        ++i;
        continue;
      }
      if (hits) {  // those that came with the end
        int got = 0;
        while (s.drain_hits(mine[i], h.data(), static_cast<int>(h.size()), &got) == seats::Answer::kOk && got > 0) {
          for (int k = 0; k < got; ++k) {
            const int sc = h[k].volume >= 0 ? scorer_of[static_cast<std::size_t>(h[k].volume)] : -1;
            if (sc >= 0) { row[sc] += h[k].edep; }
          }
        }
      } else {
        s.scores(mine[i], row, scorers);
      }
      s.close_event(mine[i]);
      mine[i] = mine.back();
      number[i] = number.back();
      mine.pop_back();
      number.pop_back();
      any = true;
    }
    if (!any && !mine.empty()) {
      seats::WaitFor w;
      w.any_event = true;
      if (trips != nullptr) { w.work = seats::bit(seats::Work::kHostTrack); }
      w.seconds = 0.01;
      s.wait(c, w);
    }
  }
  s.detach(c);
}

}  // namespace

int main(int argc, char** argv) {
  int n = 20000;
  bool wrong = false, parent_step = false, host = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "-wrong") == 0) {
      wrong = true;
    } else if (std::strcmp(argv[i], "-parent-step") == 0) {
      parent_step = true;
    } else if (std::strcmp(argv[i], "-host") == 0) {
      host = true;
    } else {
      n = std::atoi(argv[i]);
    }
  }
  auto* rm = new G4RunManager;
  if (!scenes::Install("B1", rm)) {
    std::printf("the scene B1 is not in this program: link src/scenes/scene_b1.cu\n");
    return 1;
  }
  rm->Initialize();
  auto& engine = rm->GetEngine();
  const auto& volumes = rm->GetScene().volumes;
  std::vector<int> scorer_of;
  for (const auto& v : volumes) { scorer_of.push_back(v.score_index); }

  const Beam beams[] = {{"6 MeV photons", ParticleType::kGamma, 22, 6.0},
                        {"8 MeV electrons", ParticleType::kElectron, 11, 8.0},
                        {"8 MeV positrons", ParticleType::kPositron, -11, 8.0}};
  constexpr unsigned int kSeed = 16777216u * 49u;
  int bad = 0;
  for (const Beam& b : beams) {
    if (host && b.type != ParticleType::kElectron) { continue; }
    std::vector<Primary<double>> prim(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      Primary<double>& p = prim[static_cast<std::size_t>(i)];
      p.pos = Vec3<double>{160.0 * ((i % 97) / 97.0 - 0.5), 160.0 * ((i % 89) / 89.0 - 0.5), -150.0};
      p.dir = Vec3<double>{0, 0, 1};
      p.ekin = b.mev;
      p.particle = b.type;
    }
    Keep keep;
    std::vector<double> sum, sq;
    engine.BeamOn(n, prim.data(), kSeed, sum, sq, vis::TrajectoryBuffer{}, &keep, 0);
    // An event that reaches a scorer: with any other the swap goes unseen (event 5, the first choice, did).
    int swapped = -1;
    for (std::size_t i = 0; wrong && swapped < 0 && i < keep.dose.size(); ++i) {
      if (keep.dose[i] > 0) { swapped = static_cast<int>(i) / keep.scorers; }
    }
    if (host) {
      const seats::Config::HostAbove above{11, 4.0};
      seats::Config c;
      c.open_events = 4096;
      c.seed = kSeed;
      c.host_above = &above;
      c.n_host_above = 1;
      for (seats::Side& s : c.side) { s = seats::Side::kDeviceOnly; }
      std::vector<double> dose(keep.dose.size(), 0.0);
      std::vector<int> marks(4, 0);
      std::atomic<long long> trips{0};
      seats::Ledger ledger;
      {
        auto service = engine.Serve(c);
        std::vector<std::thread> t;
        for (int k = 0; k < 4; ++k) {
          t.emplace_back(Serve, std::ref(*service), std::cref(prim), b.pdg, k, 4, 1000, false, 0, kSeed,
                         std::cref(scorer_of), keep.scorers, -1, &dose, &marks, &trips);
        }
        for (std::thread& x : t) { x.join(); }
        service->finish(&ledger);
      }
      const bool fine = ledger.closes() && trips >= n;
      std::printf("%-16s host: %d events, %lld trips to the host and back, the ledger %s\n", b.name, n, trips.load(),
                  ledger.closes() ? "closes" : "does not close");
      if (!fine) { ++bad; }
      continue;
    }
    for (const int way : {0, 1, 2}) {
      const bool hits = way == 1;
      const int keyed = (way == 2) ? (parent_step ? 2 : 1) : 0;
      seats::Config c;
      c.open_events = 4096;
      c.scoring = hits ? seats::Scoring::kHits : seats::Scoring::kSums;
      c.seed = kSeed;
      for (seats::Side& s : c.side) { s = seats::Side::kDeviceOnly; }
      std::vector<double> dose(keep.dose.size(), 0.0);
      std::vector<int> marks(4, 0);
      seats::Ledger ledger;
      {
        auto service = engine.Serve(c);
        std::vector<std::thread> t;
        for (int k = 0; k < 4; ++k) {
          t.emplace_back(Serve, std::ref(*service), std::cref(prim), b.pdg, k, 4, 1000, hits, keyed, kSeed,
                         std::cref(scorer_of), keep.scorers, swapped, &dose, &marks, nullptr);
        }
        for (std::thread& x : t) { x.join(); }
        service->finish(&ledger);
      }
      int off = 0, first = -1, hit = 0;
      double worst = 0;
      for (std::size_t i = 0; i < dose.size(); ++i) {
        const double a = keep.dose[i], d = dose[i], m = std::fmax(std::fabs(a), std::fabs(d));
        hit += (m > 0) ? 1 : 0;
        const double r = (m > 0) ? std::fabs(a - d) / m : 0;
        worst = std::fmax(worst, r);
        if (r > 1e-9) {
          ++off;
          if (first < 0) { first = static_cast<int>(i) / keep.scorers; }
        }
      }
      const int wrong_marks = marks[0] + marks[1] + marks[2] + marks[3];
      std::printf("%-16s %s: %d events, %d with a dose, worst difference %.2g, %d beyond 1e-9 (first %d), "
                  "%d wrong marks; %llu steps, %llu redone\n",
                  b.name, way == 2 ? "keys" : (hits ? "hits" : "sums"), n, hit, worst, off, first, wrong_marks,
                  static_cast<unsigned long long>(ledger.steps),
                  static_cast<unsigned long long>(ledger.wide_steps));
      // An empty comparison proves nothing: a good part of these events must reach the scorer.
      // 548 of 20,000 electrons reach a scorer, so one in 100 is the floor under which nothing was compared.
      if (off > 0 || wrong_marks > 0 || hit < n / 100) { ++bad; }
    }
  }
  std::printf("test_seat_service: %s\n", bad == 0 ? "all passed" : "FAILED");
  return bad == 0 ? 0 : 1;
}
