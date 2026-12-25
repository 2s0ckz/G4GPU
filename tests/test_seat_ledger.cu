// THE LEDGER MUST BE ABLE TO FAIL (docs/RISK.md V1004). It once printed "closes" over a run that had lost a fifth of its
// steps. So one track is lost on purpose at each place where one could be, and each term of the kernels' counts is left
// out in turn, and every time the run must stop at a scan and say that the ledger does not close. No dose is looked at.
//
//   test_seat_ledger [number of one case] [-nuclear]
//
// `-nuclear`: the losses that need a photonuclear reaction too, for a build that has the interaction units.
// It runs four other tests as children: test_rare_shower_lose, test_seat_service_lose, test_seat_energy_lose and test_seat_scores_lose, which are
// those tests linked with the units seats and gamma compiled with -DG4GPU_SEATS_SABOTAGE. The losses in a
// step are a photon's.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace {

struct Case {
  int lose;          ///< G4GPU_SEATS_LOSE
  const char* what;
  const char* run;
  const char* set;   ///< a further variable, or empty
  bool nuclear = false;
  const char* says = "the ledger does not close";
};
#define RARE ".\\test_rare_shower_lose.exe 200000 "
#define ENERGY ".\\test_seat_energy_lose.exe "
#define SCORES ".\\test_seat_scores_lose.exe "
#define SERVE ".\\test_seat_service_lose.exe 20000 "
const Case kCases[] = {
    // Nothing lost: the same children must pass, or a stop of theirs says nothing.
    {0, "nothing", RARE "-way 0", ""},
    {0, "nothing, in place", RARE "-way 0", "G4GPU_SEATS_FLOW=0"},
    {0, "nothing, one seat a step", RARE "-way 2", ""},
    {0, "nothing, a table of 2,000 seats", RARE "-way 0", "G4GPU_SEATS=2000"},
    {0, "nothing, with trips to the host", SERVE "-host", ""},
    {0, "nothing, by the energy", ENERGY, ""},
    // One track, in a step.
    {1, "a survivor, flowing", RARE "-way 0", ""},
    {1, "a survivor, in place", RARE "-way 0", "G4GPU_SEATS_FLOW=0"},
    {2, "an ended track that keeps its seat, flowing", RARE "-way 0", ""},
    {2, "an ended track that keeps its seat, in place", RARE "-way 0", "G4GPU_SEATS_FLOW=0"},
    {3, "a child, flowing", RARE "-way 0", ""},
    {3, "a child, in place", RARE "-way 0", "G4GPU_SEATS_FLOW=0"},
    {4, "a survivor that took a place at the head", RARE "-way 0", ""},
    {5, "the track of a step given back, flowing", RARE "-way 2", ""},
    {5, "the track of a step given back, in place", RARE "-way 2", "G4GPU_SEATS_FLOW=0"},
    // What the ledger cannot see: a track counted as ended that still had its energy. The balance of energy does.
    {6, "a track ended with energy left", ENERGY, "", false, "energy is missing"},
    // One term of the kernels' counts.
    {10, "the count of tracks read", RARE "-way 0", ""},
    {11, "the count of tracks ended", RARE "-way 0", ""},
    {12, "the count of survivors", RARE "-way 0", ""},
    {14, "the count of steps given back", RARE "-way 2", ""},
    {15, "the count of children", RARE "-way 0", ""},
    // One track, between the steps.
    {20, "a track on its way to the host", SERVE "-host", ""},
    {21, "a track given to the host and kept", SERVE "-host", ""},
    {23, "the captain's own track", RARE "-way 0", "G4GPU_SEATS=2000"},
    {24, "a child of the captain's", RARE "-way 0", "G4GPU_SEATS=2000"},
    {25, "a track from the captain's line into the table", RARE "-way 0", "G4GPU_SEATS=2000"},
    {26, "a primary", RARE "-way 0", "G4GPU_SEATS_LOSE_AT=1"},
    {28, "a track, when a scattered table is packed", RARE "-way 1", ""},
    {29, "the tracks left behind by a flowing launch", RARE "-way 2", ""},
    // Of a reaction.
    {13, "the count of steps that filed a reaction", RARE "-way 0", "", true},
    {22, "a filed reaction", RARE "-way 0", "", true},
    {27, "a product on its way into the table", RARE "-way 0", "", true},
    {31, "a reaction that found no place, taken for made", SCORES, "", true},
    // What no ledger sees: a neutrino booked by a step and again when that step is taken again.
    {0, "nothing, voxels and neutrinos", SCORES, "", true},
    {30, "a neutrino, booked twice", SCORES, "", true, "test_seat_scores: FAILED"},
};


int Run(const char* command, std::string* said) {
  FILE* p = _popen((std::string(command) + " 2>&1").c_str(), "r");
  if (p == nullptr) { return -1; }
  char line[1024];
  while (std::fgets(line, sizeof line, p) != nullptr) { *said += line; }
  return _pclose(p);
}

}  // namespace

int main(int argc, char** argv) {
  int only = -1;
  bool nuclear = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "-nuclear") == 0) {
      nuclear = true;
    } else {
      only = std::atoi(argv[i]);
    }
  }
  if (!nuclear) {
    for (const char* v : {"G4GPU_PHOTON_NUCLEAR", "G4GPU_ELECTRO_NUCLEAR", "G4GPU_MUON_NUCLEAR"}) { _putenv_s(v, "0"); }
    _putenv_s("G4GPU_INTERACTION_SLOTS", "128");
  }
  int bad = 0, at = -1;
  std::map<std::string, bool> pairs;
  for (const Case& c : kCases) {
    if (++at != only && only >= 0) { continue; }
    if (c.nuclear && !nuclear) { continue; }
    std::string further = c.set;
    const std::size_t eq = further.find('=');
    const std::string name = further.substr(0, eq);
    _putenv_s("G4GPU_SEATS_LOSE", std::to_string(c.lose).c_str());
    if (!name.empty()) { _putenv_s(name.c_str(), further.c_str() + eq + 1); }
    std::string said;
    int code = Run(c.run, &said);
    if (said.find("ledger") == std::string::npos && said.find("FATAL") == std::string::npos) {
      // It never came as far as a run. That says nothing about any case, so none is counted.
      std::printf("%s\ntest_seat_ledger: STOPPED at case %d, its program printed no ledger (exit %d)\n", said.c_str(), at, code);
      return 2;
    }
    // How often it was planted, from the run's own lines. A loss that never happened proves nothing, whatever the run said.
    long long times = 0;
    const std::string mark = "planted: loss " + std::to_string(c.lose) + ", ";
    for (std::size_t p = said.find(mark); p != std::string::npos; p = said.find(mark, p + 1)) { times += std::atoll(said.c_str() + p + mark.size()); }
    // The same run with nothing lost. A stop says nothing about the loss if the run fails without it too.
    bool sound = true;
    if (c.lose != 0) {
      const std::string key = std::string(c.run) + c.set;
      if (pairs.find(key) == pairs.end()) {
        _putenv_s("G4GPU_SEATS_LOSE", "0");
        std::string pair;
        pairs[key] = Run(c.run, &pair) == 0 && pair.find("all passed") != std::string::npos;
      }
      sound = pairs[key];
    }
    if (!name.empty()) { _putenv_s(name.c_str(), ""); }
    const std::size_t found = said.find(c.says);
    const bool good = c.lose == 0 ? (code == 0 && said.find("all passed") != std::string::npos)
                                  : (times > 0 && sound && code != 0 && found != std::string::npos);
    std::string text = found == std::string::npos ? "exit " + std::to_string(code)
                                                  : said.substr(found, said.find('\n', found) - found);
    if (c.lose != 0) { text += times > 0 ? " | planted " + std::to_string(times) + " times" : " | NEVER PLANTED: this run shows nothing"; }
    std::printf("%s %2d lost: %s: %s%s\n", good ? "ok  " : "FAIL", at, c.what, text.c_str(),
                c.lose == 0 ? "" : (sound ? " | without the loss: passes" : " | WITHOUT THE LOSS IT FAILS TOO"));
    std::fflush(stdout);
    if (!good) { ++bad; }
  }
  std::printf("test_seat_ledger: %s\n", bad == 0 ? "all passed" : "FAILED");
  return bad == 0 ? 0 : 1;
}
