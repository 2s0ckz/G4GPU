# What keeps Geant4's 197 example programs from building here

All of 11.1.1's `examples/` directories with a `main`. **One builds complete and unchanged: basic B1** (every source through the host compiler, headers of 9c25f6bf). For the others a script read
each source and noted every Geant4 name that is used and not here. That finds what is asked for; it does not prove that nothing else is in the way, so **every number of completed programs
below is an upper limit**. The compiler's first complaint is in the script's list for 111 of the 118 programs where it names a header; the other seven are six headers in a `shared` folder that
the compile run did not look into, and one random engine.

**File by file** (V1218, 2026-12-25): 145 of 251 run classes, 133 of 328 detectors and 11 of 208 main programs compile unchanged; 116, 116 and 11 at 9c25f6bf. Compiling is all that says.

**First thing in the way** (compiler): a physics list of the program's own 63 programs, `FTFP_BERT` 27, parallel worlds or scoring meshes 15, fields 7, all others 6 or fewer.

**All things in the way.** "Alone": programs that need only this one (and small names). A program needs 5 of the 21 kinds in the middle of the list; only 8 need one or none.

| | what is asked for | programs | alone | what it means here |
|---|---|--:|--:|---|
| T | names without use, `G4UIterminal`, visualisation, thread classes, small helpers | 171 | 3 | host only, many small headers |
| S | actions that see each step or track (33 a stepping action alone, 78 with tracking or stacking) | 125 | 0 | the program's class compiled for the card, or steps sent to the host |
| C | a physics list of its own made of constructors, particle constructors | 112 | 1 | host only, as long as the constructors are QBBC's |
| P | process classes, 69 of them registering processes one by one | 98 | 0 | host only for a fixed set of processes; free combinations are not possible with today's units |
| L | `FTFP_BERT`, its constructors, or the list factory | 94 | 1 | physics: Bertini up to 6 GeV with FTFP above, Geant4's elastic; much of it is ported for QBBC |
| H | hits and own detectors (42 with an own `G4VHit`, 42 read scorers event by event) | 84 | 0 | the second half is there since V1216; own hits need S |
| Q | `G4EmCalculator`, `G4LossTableManager`, cross sections asked on the host | 57 | 0 | mostly host only, from the tables that exist |
| X | navigator, transportation manager, some solids and helpers | 54 | 1 | host only, except own solids |
| F | fields (20 of the 50 only `G4GlobalMagFieldMessenger`, whose field is zero by default) | 50 | 0 | card: curved steps; host only for a zero field |
| E | EM options 1 to 4, SS, GS, WVI (29 with option 3 or 4) | 45 | 0 | physics |
| W | Livermore, Penelope, LowEP, atomic deexcitation | 41 | 0 | physics |
| N | other hadronic lists and constructors: QGSP, HP, INCL | 37 | 0 | physics |
| U | user limits | 37 | 0 | card, small |
| G | regions with cuts of their own | 34 | 0 | card: material rows exist; `G4Region` to be compared |
| D | DNA and chemistry | 32 | 0 | physics, a project of its own |
| R | radioactive decay | 31 | 0 | physics |
| M | parallel worlds, `/score/` meshes | 28 | 0 | meshes: `G4VoxelGrid` exists; parallel worlds: card |
| ! | other libraries (ROOT 8, HepMC or Pythia 4, MPI 4, DICOM, others) | 20 | 0 | not ours |
| Z | exotic physics, fast simulation, polarisation, crystals | 18 | 0 | physics, one by one |
| B | biasing | 15 | 0 | card: weights exist |
| J, O | GDML 11, optical photons 10 | 21 | 0 | GDML host only; optical physics |

**Which additions together** (T counted as done). Best set of each size, by trying all:

| additions | programs | | additions | programs |
|---|--:|---|---|--:|
| L or C or X | 5 | | L C S D H P | 31 |
| L S | 10 | | L C S D H P B | 38 |
| L C S | 16 | | L C S P H F U X + D | 53 |
| L C S D | 23 | | all but `!` | 177 |

There is no short way: nothing below four additions reaches 20 programs. By kind of example:

| set | all 197 | basic (10) | medical and advanced without DNA (35) | electromagnetic (19) | hadronic (17) |
|---|--:|--:|--:|--:|--:|
| L S F | 12 | 3 | 0 | 0 | 3 |
| L S F H U X | 24 | 7 | 1 | 0 | 4 |
| with R C M | 37 | **10** | 1 | 0 | 4 |
| with E W G P Q | 80 | 10 | 17 | 12 | 10 |
| with N | 105 | 10 | 26 | 13 | 15 |
| with B J O | 129 | 10 | 30 | 13 | 16 |
| with D Z | 177 | 10 | 31 | 19 | 17 |

**The programs' own physics lists** (108 programs have one). **None contains only QBBC's constructors.** 9 register transport alone (`particleGun`, `exgps`, ...), 30 are made of constructors, each with at least one
that QBBC lacks, 69 register processes themselves. Nearest: B3a and B3b lack only `G4RadioactiveDecayPhysics`, air_shower only `G4OpticalPhysics`, HGCal_testbeam what FTFP_BERT needs. In 33 lists the EM
option 0 that is here is one of the choices, so such a list could run with that choice and refuse the others by name.

**Which physics lists the 197 ask for** (V1218, 2026-12-25; each program once, read from the source without its comments). A list for the user's choice, nothing of it is begun.

| list | programs |
|---|--:|
| a modular list of its own | 81 |
| a `G4VUserPhysicsList` of its own | 27 |
| `FTFP_BERT` by name | 53 |
| the list factory: the name comes from a command, an argument or `PHYSLIST`, mostly `FTFP_BERT` by default (py8decayer names none, CaTS was not read further) | 13 |
| `QGSP_BERT` 4, `QBBC` 4, `QGSP_BIC_HP` 3, `Shielding` 2, `QGS_BIC` 1, `QGSP_BIC` 1 | 15 |
| none found (read-out programs, visualisation, own processes) | 8 |

What the 81 modular lists name most (one list may offer several by a command): `G4DecayPhysics` 38, EM option 3 32, option 0 31, option 4 30, Livermore 25, Penelope 24, DNA 22, options 1 and 2 21 each, `G4RadioactiveDecayPhysics` 15,
`G4HadronElasticPhysics` 13.

**Lists alone open few whole programs**: by the headers they read, 1 now, 6 with the reference lists by name (B4a, AnaEx01, AnaEx03, movies, ICRP145), 11 when a program may have its own list as well. Upper limits, not compiled as a whole;
ICRP145's main program stopped at `G4VisManager::Initialise` in the trial below.

**For the main programs alone** (the file with `main` and the headers it reads) the lists are most of it. Compiled in a scratch copy where the names of the lists, and then three small names, exist without any physics behind them:

| there is | main programs of 208 that compile |
|---|--:|
| what is there now | 11 |
| the reference lists by name | 22 |
| own lists too | 68 |
| 1. `G4VSteppingVerbose`, which a program may name and make | +7 |
| 2. `G4Threading` without an include of its own, as Geant4's header of the lists brings it (there since V1218) | +6 |
| 3. `G4UserStackingAction::ClassifyNewTrack` and its answers | +5 |
| all of these | 86 |

**Without the lists the three open one program (lArCal).** They are small only as names: a main program that compiles is not a program that runs. A stacking action goes on being refused at `SetUserAction`, and a stepping printout has no
steps to print. Next after them, by their headers alone: `G4StepLimiterPhysics` 4 (B2a, B2b, field02, field03; B5 needs a field too), `G4TScoreNtupleWriter` 3 (B3a, B3b, B4d), GDML 3. Not small: `G4ParticleHPManager` 8 (the HP neutron), biasing 7, DNA chemistry 6.
