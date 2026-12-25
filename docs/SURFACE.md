# What a program can call, and what it does

Every class and setter of `src/g4` that a program written for Geant4 can call, looked at once for calls that are taken and change nothing (docs/RISK.md V1131 to
V1134). Three kinds are allowed:

- **works**: as in Geant4 11.1.1, or the difference stands in the line;
- **refuses**: the program ends with code 2, the name of the call and what to use instead. What `Initialize()` finds ends it at the run (`G4RunManager::Refusal`);
- **no effect**: taken, and no result depends on it.

What is not in the headers does not compile, which nobody can miss; the most common of these names have a header that gives the reason (V1214). That is the case for `G4UserLimits` and the step limiter, `G4Region` and `G4ProductionCuts`, `G4FieldManager` and every field,
`G4SDParticleFilter` and `SetFilter`, `G4VUserTrackInformation` and its kin, `G4PSPassageCellCurrent` and every other scorer that is not named here,
a `ConstructProcess` or `ConstructParticle` of the user's own (both are final), `G4PVDivision` and assemblies.
Commands that are neither in the last table nor the program's own are refused by name, and a macro stops there.

**Rule for a new class:** it gets its line here, and a line without a test in the last column says why none is needed.

## Known differences

| what | how large | when it goes |
|---|---|---|
| the dose of a volume that has daughters, or that others overlap | the energy over the mass of the part that is the volume's own. Geant4 divides by the whole solid, so its dose is smaller by that share. The run prints the mass | stays |
| a dose over several volumes, or several copies of one | one dose, all energy over all mass; Geant4 keeps the copy numbers apart | with more slots a volume |
| the numbers of events in the engine's messages and in step records | they count primaries where an event has several; the run says so | next version |

## The run

| call | what it does | test |
|---|---|---|
| `G4RunManager::Initialize`, `BeamOn(n)`, `SetUserInitialization`, `SetUserAction` (generator, run, event, stepping) | work. No physics list means QBBC (Geant4 refuses) | test_surface, test_gun_run |
| `SetUserInitialization` and `SetProcesses` after `Initialize` | refuse | test_surface |
| a second `Initialize`, `ReinitializeGeometry`, `DefineWorldVolume`, `GeometryHasBeenModified`, `PhysicsHasBeenModified` | as in Geant4; a volume, scorer, detector or cut that differs is seen without them (V1138). | test_rerun, test_surface |
| `G4GeometryManager`, `G4SolidStore`, `G4LogicalVolumeStore::Clean`, `G4PhysicalVolumeStore::Clean` | work; the volumes are not deleted, and `OpenGeometry` has nothing to open | test_rerun |
| `G4Exception`, `G4VExceptionHandler` | as in Geant4; `RunMustBeAborted` and `EventMustBeAborted` during a run end the program | test_rerun |
| `G4UnitDefinition`, `G4BestUnit` | Geant4's table of units; one that does not exist ends the program | test_ui_commands |
| `G4StateManager` | the states of Geant4; `EventProc` while the actions of an event are called, which is after its transport | test_ui_commands |
| `BeamOn(n, macro, n_select)` | refuses a macro | test_surface |
| `G4UserTrackingAction`, `G4UserStackingAction` | refuse | test_surface |
| `G4UserSteppingAction` | one aggregated step an event for each scored volume, not single steps (`G4Step.hh`); refuses without a scored volume. Single steps: `G4VUserDeviceSteppingAction` | test_surface, test_step_hook |
| `G4UserEventAction`, `G4Event` | number of the event. An event of several primaries is one event. Its vertices are there in `GeneratePrimaries` only, and refuse later | test_gun_run, test_surface |
| `G4VUserActionInitialization::BuildForMaster` | not called, as in a Geant4 program without threads | - |
| `G4RunManagerFactory::CreateRunManager(type, ...)`, `SetNumberOfThreads`, `/run/numberOfThreads` | no effect: there is one kind of run, and one thread calls the program's classes. A run says so once if more than one was asked for | test_run |
| `GetNumberOfThreads` | 1, as Geant4's serial manager | test_run |
| `SetVerboseLevel`, `SetPrintProgress`, `SetRandomNumberStore` | no effect: text and files only | - |
| `G4Run`, `G4UserRunAction::GenerateRun`, `RecordEvent`, `Merge`, `isMaster`, `GetRunID`, `GetNonConstCurrentRun` | as in a sequential run of Geant4: one run object sees every event in order, after `EndOfEventAction`; `Merge` is never called (V1205) | test_run |
| `BeamOn(0)` | makes the tables; no user action hears of it, as in Geant4 (V1205) | test_run |
| `G4RunManager::GetCurrentEvent`, `G4EventManager::GetConstCurrentEvent` | as in Geant4, during the actions of an event. In `GeneratePrimaries` the run's `GetNumberOfEvent()` is still 0: all events are made before the first is transported | test_run |
| `AbortRun` during a run, `KeepTheCurrentEvent`, `AbortCurrentEvent` | refuse (V1205) | test_run |
| `G4StatDouble`, `G4Random::getTheSeed` | work, the same numbers (V1205) | test_small |
| `G4Random::showEngineStatus` | says where the host's generator stands, which is not CLHEP's (V1205) | - |
| `G4Accumulable`, `G4AccumulableManager` | work; `Merge` has nothing to merge | the B1 runs |
| `G4AnalysisManager`, `G4CsvAnalysisManager`, `/analysis/` | work; the files are csv, and equal to those of 11.1.1. root, xml, hdf5 and plotting are refused at `OpenFile`: `/analysis/setDefaultFileType csv` (V1204) | test_analysis |
| `CreateH1(name, title, edges)`, `/analysis/h2/setX`, `setY` | do nothing but warn, as in 11.1.1 (V1204) | test_analysis |

## The primaries

| call | what it does | test |
|---|---|---|
| `G4ParticleGun(n)`, `SetNumberOfParticles` | works | test_gun_run |
| position, direction, energy, momentum, time, definition | work; a new gun shoots 1 GeV along +x, as in Geant4 (V1200) | test_gun_run, test_ion_gun, test_gun_position |
| `SetParticlePolarization` | zero works, anything else ends the program: no process here reads it | test_gun_position |
| `SetParticleCharge`, the Q of `/gun/ion` | no effect, in Geant4 neither: only a field reads it (V274) | - |
| `G4PrimaryVertex`, several vertices an event, changed after `AddPrimaryVertex` too | work (V1203) | test_particles, test_gun_run |
| `G4PrimaryParticle` of a definition or a PDG number, with momentum, four-momentum or energy | works, the same numbers as 11.1.1. A mass of its own (`SetMass`, or four numbers that give another) and a polarisation are refused; daughters, proper time and user information are not there (V1203) | test_particles |
| `G4ParticleTable::FindParticle` by name or PDG number, `G4IonTable::GetIon(Z, A)`, `G4Electron::Electron()` and 49 more | work; null for a name that is none. tau and the hadrons with charm or bottom are missing (V1203) | test_particles |
| `G4ParticleDefinition`: mass, charge, PDG number, type, spin, life time, baryon and lepton number, Z and A | those of 11.1.1; life time, spin and moment of an ion are refused | test_particles |
| the gun's own beams (rectangular, elliptical, isotropic, angular spread, spectrum file) | this program's, not Geant4's | test_gun_position, test_gun_run |
| `G4Random::setTheEngine`, `setTheSeed`, `setTheSeeds` | work; every engine is one Mersenne twister, whatever its name. The seed is that of the primaries and of the card, given before or after the run manager is made, between two runs, or in `GeneratePrimaries`. The first two numbers of `setTheSeeds` count (V1208) | test_seed_calls, test_surface |
| a program that never seeds | gives the same run every time, as in Geant4 | test_seed_calls |
| `G4Random::saveEngineStatus` | writes no file, and says so once: a run is repeated by its seeds (V1218) | test_small |
| `G4Random::restoreEngineStatus` | refused: the run would not be the one that the file belongs to (V1218) | test_small |
| `G4RandGauss`, `G4RandFlat`, `G4RandExponential`, `CLHEP::RandGauss` with the second number it keeps, `G4RandomDirection` | the same numbers from the same engine (V1201) | test_gps |
| `G4GeneralParticleSource`, `G4SingleParticleSource`, the `G4SPS...Distribution`, every `/gps/` command | the same primaries from the same engine as 11.1.1, several sources too (V1201) | test_gps |
| of these: the biases of `/gps/hist`, `/gps/ene/biasAlpha`, `applyEneWeight`, type `LW`, `/gps/source/flatsampling` | the same primaries and weights (V1202) | test_gps |
| `G4PrimaryVertex::SetWeight`, `G4PrimaryParticle::SetWeight` | the scorers count with the weight, `G4Step::GetTotalEnergyDeposit` without, as in Geant4; the cells of a voxel grid too (V1209) | test_weights, test_voxel_scoring |
| `G4Track::GetWeight` in a step hook | the weight of the primary | test_voxel_scoring |
| `G4Track::SetWeight` in a step hook | does not compile and says why (V1209) | - |
| biasing within a run (`G4GenericBiasingPhysics`, `G4ImportanceBiasing`, `G4WeightWindowBiasing`, `G4GeometrySampler`, `G4IStore`, `G4VBiasingOperator`) | the compiler stops and says why (V1202) | - |
| of these: a polarisation, a geantino in the run, an excited ion, type `Epn` (it ends 11.1.1 too) | refused | test_gps |

## Materials, solids, volumes

| call | what it does | test |
|---|---|---|
| `G4NistManager::FindOrBuildMaterial`, `FindOrBuildElement` by number or symbol, `FindOrBuildSimpleMaterial`, `ConstructNewMaterial` | work; an unknown name gives a null pointer and a line of text (V1212) | the NIST tests, test_own_materials |
| `GetIonisation()->SetMeanExcitationEnergy` and the numbers of `G4IonisParamMat` | as in Geant4: C, x0 and x1 move with it (V1212) | test_own_materials |
| `SetBirksConstant`, `SetMeanEnergyPerIonPair` | kept for the program; no process reads them, in Geant4 neither | test_own_materials |
| `GetRadlen`, `GetNuclearInterLength`, `GetElementVector`, `GetFractionVector`, the tables of elements and materials and their text | the same numbers and text | test_own_materials |
| `SetChemicalFormula` | the stopping powers go by it, and the mean excitation energy if it comes before the last component, as in Geant4 | test_bragg, test_own_materials |
| `BuildMaterialWithNewDensity`, `ConstructNewGasMaterial`, a `G4Material` with a base material | made and answer as in Geant4; a run with one in the geometry is refused: add the other material with the fraction 1 | test_own_materials |
| `ConstructNewIdealGasMaterial` | as in Geant4, **whose gas is 6.9% too thin**, in 11.5.0 too (G4_FINDINGS 23). For the right density give it to `ConstructNewMaterial` | test_own_materials |
| a `G4Element` put together from `G4Isotope` | compiles; a run with it is refused, the reactions draw the natural isotopes | test_own_materials |
| `G4Material(name, z, a, density)`, `AddElement` | work, with Geant4's density effect (V1134) | test_own_materials, test_surface |
| `G4Element` with a molar mass of its own | works. Its nuclei stay the natural isotopes, as in Geant4 | test_own_materials |
| `AddMaterial`, the same element twice | work | test_own_materials |
| temperature and pressure of a gas | work: they move the density effect | test_own_materials |
| the `a` of `G4Material(name, z, a, density)` | no effect, in Geant4 neither: both take the NIST element | test_own_materials |
| elements by atoms and by mass together, a mass fraction outside 0 to 1, a molar mass below Z | refused, as in Geant4 | test_surface |
| mass fractions that do not add up to 1 | scaled, with a note, as in Geant4 | test_surface |
| an own material under a NIST name | refused: Geant4 would mix the two | test_surface |
| the units and constants of `G4SystemOfUnits.hh`, `G4PhysicalConstants.hh` | the same numbers | test_own_materials |
| `ncomponents` of a material | a run is refused if fewer or more were added | test_own_materials |
| more than 32 materials in a scene | work, up to 32,767 (V1139). 256 take 6 s before the run, and 52 MB of the card | test_own_materials, test_cut_rows |
| the solids of `G4Solids.hh`, the booleans, `G4TessellatedSolid` | work | the solids' tests, test_ray_exits |
| `G4PVPlacement` in Geant4's four forms, with a matrix or a `G4Transform3D`, with the mother's logical volume or its placement | works; the matrix is the program's own and may be turned later | test_geometry_api |
| `G4PVReplica` | works for a `G4Box` in a `G4Box` along x, y or z and a `G4Tubs` in a `G4Tubs` along z, phi or rho, where the solid is the cell that Geant4 cuts out of the mother. Refused: every other pair, a solid of another size, rings with volumes in them | test_geometry_api |
| `G4PVParameterised`, `G4VPVParameterisation` | solid, dimensions, material and place by the copy's number. Refused: a nested one, and more than 100,000 copies; a phantom is a `G4VoxelGrid` | test_geometry_api |
| a scorer in a volume with copies | its total is one sum over all copies; the maps of the events have each copy number (V1216). `GetCopyNumber` of a touchable is refused there, but in a program that includes `G4THitsMap.hh` each placed copy has a step of its own and says its number | test_hits |
| `G4ThreeVector`, `G4RotationMatrix`, `G4Transform3D`, `G4Translate3D`, `G4RotateX3D` and their kin | CLHEP's numbers to the last digit | test_geometry_api |
| a detector as an argument of `G4LogicalVolume`, `G4LogicalVolume::SetSensitiveDetector` | works, and takes the place of the one before, as in Geant4 | test_geometry_api |
| a field manager or `G4UserLimits` as an argument of `G4LogicalVolume` | refused unless null | - |
| `G4GlobalMagFieldMessenger`, `/globalField/setValue`, `/globalField/verbose` | work for a field of zero, which is no field in Geant4 either; any other is refused (V1218) | test_ui_commands, test_small |
| a `G4Trap` whose side faces are no planes | refused as in Geant4 (GeomSolids0002, more than 1e-6 mm off); the builder leaves it out and says why (V1211) | test_geometry_api |
| `G4PVPlacement(..., pMany, copy, pSurfChk)` | `pMany` is not used in Geant4 either; `pSurfChk` only looks for overlaps there, here the builder does it | - |
| `G4LogicalVolume::GetMass(forced, propagate)` | works, with the daughters and their copies; of rings along rho Geant4 takes the given solid for each, and so does this | test_own_materials, test_geometry_api |
| `G4VVisManager::GetConcreteInstance` | null, as in Geant4 without a vis manager: what a program would draw itself is not drawn | test_geometry_api |
| `SetVisAttributes`, `G4VisAttributes`, `G4Colour`, the vis manager | no effect on a result; the viewer shows visibility, colour, opacity and wire frames | test_geometry_api |
| `CADMesh` `SetReverse` | no effect: inside is found by counting crossings | - |
| `CADMesh` `GetSolid(name)` | refuses: a file is one solid here | test_surface |

## Physics

| call | what it does | test |
|---|---|---|
| `QBBC` | works | the physics tests |
| `G4PhysListFactory` | QBBC; another name is known and refused (V1203) | test_small |
| `G4Cache`, `G4VectorCache`, `G4MapCache`, `G4AutoLock`, `G4Threading`, `G4Timer`, `G4VStateDependent`, `G4AutoDelete`, `G4DataVector` | work; one thread, the master (V1203) | test_small |
| `CLHEP/Units`, `CLHEP/Random` (RandFlat, RandGauss, RandGaussQ, RandExponential), `CLHEP/Vector` (Hep3Vector, HepRotation) | every unit and constant has 11.1.1's value. At global scope `mL`, `km2`, `ampere`, `watt`, `lumen` and 25 more are missing: write `CLHEP::` | test_small |
| any other `G4VUserPhysicsList` or `G4VModularPhysicsList`, `RegisterPhysics` of a constructor that is not there, `G4EmStandardPhysics_option4` | refused | test_surface |
| `SetDefaultCutValue`, `SetCutValue`, `/run/setCut` | one cut for gamma, e-, e+ and proton; refuse four that differ. After `Initialize` the next run has the cut | test_surface, test_rerun |
| `SetCutsWithDefault`, `DumpCutValuesTable` | no effect: the first repeats the default, the second prints | - |
| `G4EmParameters::SetUseICRU90Data` | works; refused at the run if it was changed after `Initialize` | test_icru90, test_surface |

## Scorers

| call | what it does | test |
|---|---|---|
| `G4Event::GetHCofThisEvent`, `G4HCofThisEvent`, `G4THitsMap` and its three kin, `G4SDManager::GetCollectionID`, `G4HCtable` | the energy and dose of each event by copy number, with the same numbers, keys and values as 11.1.1. The maps are empty in `BeginOfEventAction`, full in `EndOfEventAction` and `RecordEvent`, gone after that. Refused at `GetHC`: a scorer with `Accept`, `G4PSEnergyDeposit3D`, a depth beyond the world, the dose of a voxel grid, the dose of a parameterised volume by its mother's number, two scorers of one name (V1216) | test_hits |
| the depth and the unit of a scorer, `SetUnit`, `GetUnitValue`, `GetPrimitive` | as in Geant4; the depth says whose copy number is the key of the maps (V1216) | test_hits |
| `G4StatAnalysis` | works; its figure of merit has the time of the processor and not that of the card (V1216) | test_small |
| `G4PSEnergyDeposit` | its total is in MeV | test_surface |
| `G4PSDoseDeposit` | its `total`, a member of ours alone, is in Gy as a plain number (a map of an event has Geant4's inner unit, 1 Gy = 1e-12): the energy over the mass of its volumes, less what daughters and higher layers take away; for a `G4VoxelGrid` the sum over its cells (V1217). Over several volumes that is one dose; the maps of the events keep each copy number apart, as in Geant4 | test_surface, test_scored_mass |
| `G4PSEnergyDeposit3D` | MeV a cell of a `G4VoxelGrid` | test_voxel_scoring |
| `G4PSTrackLength`, `G4PSCellFlux`, `G4PSNofStep`, `kFlatSurfaceFlux` | refused | test_surface |
| several scorers of one detector, several detectors of one volume (`G4MultiSensitiveDetector`), one detector on several volumes | work | test_surface |
| `Accept` (this program's filter) | the event's sum in the scorer's own quantity | test_gun_run, test_surface |
| a `G4VSensitiveDetector` or a scorer class of the user's own | refused: `ProcessHits` and `GetIndex` cannot be called | test_surface, test_hits |
| `SetSensitiveDetector(name, sd)` where several volumes have the name | refused without `multi`, as in Geant4 | test_surface |

## `G4Step`, as the stepping action has it

| call | what it does | test |
|---|---|---|
| `GetTotalEnergyDeposit`, the volume of `GetPreStepPoint()->GetTouchableHandle()` | the event's energy in that volume | test_surface |
| `GetStepLength`, `GetDeltaTime`, `GetTrack`, `GetPostStepPoint`, a point's position, energy and time | refuse | test_surface |
| a touchable's mother; copy number and translation where the volume has several placements | refuse | test_surface |

## Commands

| command | what it does |
|---|---|
| `/run/initialize`, `/run/beamOn`, `/control/execute`, `/control/echo`, `/random/setSeeds`, `/gun/particle`, `/gun/energy`, `/gun/position`, `/gun/direction`, `/gun/momentum`, `/gun/momentumAmp`, `/gun/time`, `/gun/number`, `/gun/ion` | as in Geant4; a number that is missing or cannot be read is refused, a missing unit is Geant4's (GeV, cm, ns) and is printed; a unit of something else ("/gun/energy 6 cm") is refused; `/gun/polarization` other than zero is refused |
| `/control/`: `alias`, `unalias`, `{name}`, `loop`, `foreach`, `if`, `strif`, `doif`, `strdoif`, `ifBatch`, `ifInteractive`, `doifBatch`, `doifInteractive`, `add`, `subtract`, `multiply`, `divide`, `remainder`, `getVal`, `getEnv`, `macroPath`, `useDoublePrecision`, `verbose` | as in Geant4: 269 lines compared with 11.1.1 (V1137). `getVal` of a command of Geant4's own: `/gun/energy`, `position`, `direction`, `number`, `particle` | test_ui_commands |
| `/control/saveHistory`, `stopSavingHistory`, `shell`, `listAlias`, `manual` | work | - |
| `/control/createHTML` | refused | - |
| a program's own: `G4UImessenger`, `G4UIcommand`, `G4UIparameter`, every `G4UIcmdWith...`, `G4GenericMessenger` | as in Geant4: 657 lines compared with 11.1.1 (V1137, V1218, test_ui_commands). A command that Geant4 has stays Geant4's |
| `/gps/...` | as in Geant4, codes included, but for what is refused under "The primaries" (V1201, test_gps) |
| `/run/setCut`, `/run/reinitializeGeometry`, `/run/geometryModified`, `/run/physicsModified`, `/control/suppressAbortion` | as in Geant4 (V1138, test_rerun) |
| `/random/resetEngineFrom` | refused: no file of the engine is written; a run is repeated by `/random/setSeeds` |
| `/random/setSavingFlag`, `saveThisRun`, `saveThisEvent`, `setDirectoryName` | no effect; they say that no file is written |
| every `verbose`, `/run/printProgress`, `/run/numberOfThreads` | no effect |
| `G4UIterminal` with `G4UItcsh`, `G4UIcsh` or another shell | reads commands until `exit` or the end of the input. They need their whole path: `ls`, `cd`, `help` and the history are not there (V1218) | test_small |
| `/vis/...` | to the viewer; one that fails does not stop a macro |
| `/run/setBatchSize`, `/gun/spectrum`, `/gun/beamRectangular` and the gun's other beams | this program's own |

## What the refused scorers need in the kernels

For the next build of all units. The stepping kernels add `edep` to the one slot of a volume, and only there.

- **Track length**: the true length of every step in the volume, of neutral particles too and of steps without a deposit. Those reach no scoring code today.
- **Cell flux**: the same number, divided by the volume on the host. It needs nothing more in the kernels.
- **Number of steps**: 1 a step. Comparable with Geant4 only where the port ends its steps at the same places; that is to be tested first.
- **More than one slot a volume** (energy, length, count): a mask of the wanted ones beside the slot, `G4Flatten` and `G4SDManager::SlotFor`, so that a volume that scores energy alone pays nothing.
- **Filters by particle and energy** (`G4SDParticleFilter`): a mask of species a slot. The step tally does it today.
- Four cuts that differ, and regions: host code only from V1136 on.
