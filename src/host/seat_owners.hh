// Which events have tracks waiting for their thread, by the thread that opened them. Nobody else may take those (C2, host/seats.hh), so
// "is there one for me, and of which event" is asked at every wait and by a thread with many events open at every one of them. Looked for
// among all events it cost a thread with 1,000 events sent ahead 2.5 ms an event, 47 times Geant4's own time for one (RISK V919).
// Under the lock of whoever owns it.
#pragma once
#include <set>
#include <thread>
#include <unordered_map>

#include "host/seats.hh"

namespace g4gpu::seats {

class HostTrackOwners {
 public:
  void opened(std::thread::id by) { ++threads_[by].open; }
  void closed(std::thread::id by) {
    const auto it = threads_.find(by);
    if (it != threads_.end() && --it->second.open <= 0) { threads_.erase(it); }
  }
  /// The event's list has become non-empty, or empty.
  void has(EventSlot e, std::thread::id by, bool any) {
    const auto it = threads_.find(by);
    if (any) {
      all_.insert(e);
      if (it != threads_.end()) { it->second.with.insert(e); }
    } else {
      all_.erase(e);
      if (it != threads_.end()) { it->second.with.erase(e); }
    }
  }
  /// The event `take_branch` without a name takes from: one of the caller's own, for only its thread may have them. A thread that has none
  /// open, a program with one server for all, gets anybody's.
  EventSlot choice(std::thread::id me) const {
    const auto it = threads_.find(me);
    const std::set<EventSlot>& s = it != threads_.end() ? it->second.with : all_;
    return s.empty() ? kNoEvent : *s.begin();
  }
  bool has_events(std::thread::id me) const { return threads_.count(me) != 0; }
  bool own(std::thread::id me) const {
    const auto it = threads_.find(me);
    return it != threads_.end() && !it->second.with.empty();
  }

 private:
  struct Thread {
    int open = 0;
    std::set<EventSlot> with;
  };
  std::unordered_map<std::thread::id, Thread> threads_;
  std::set<EventSlot> all_;
};

}  // namespace g4gpu::seats
