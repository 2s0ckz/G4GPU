# What is ported, and what is not

An inventory of Geant4 11.1.1's three process trees against this port, class by class.

```
source/processes/electromagnetic     568 headers, 10 subdirectories
source/processes/hadronic           1235 headers,  6 subdirectories
source/processes/decay                 6 headers
```

Header count is a bad denominator - most of those are data holders, messengers and
interpolation helpers, and a third of the hadronic tree is models no reference physics list
instantiates. The denominator that means something is **what QBBC actually builds**, so every
table below is marked with whether the class is in QBBC's chain at all.

## Legend

| | |
|---|---|
| **T** | Transported. Transcribed, checked against `ref/oracle`, and reached by a particle in `stepper.cuh`. |
| **V** | Validated, not wired. Transcribed and checked by a registered test, but no species that uses it is transported yet. |
| **P** | Partial - a named sub-band or sub-case is done and the rest is refused rather than approximated. |
| **-** | Not ported. |
| **QBBC** | Whether QBBC instantiates it. `y` = yes, `opt` = only under a non-default option, `n` = no. |

---

## 1. electromagnetic/

### 1.1 standard/ (79 headers) - the core of the port

| Geant4 class | QBBC | | Where |
|---|:--:|:--:|---|
| G4KleinNishinaCompton | y | **T** | `em/gamma_processes.cuh`, `em/klein_nishina.cuh` |
| G4PairProductionRelModel | y | **T** | `em/pair_production.cuh`. 33,600 pairs on Geant4's own uniforms, energies and directions to 2e-16, LPM included (`test_pair_tape`, V1048) |
| G4MollerBhabhaModel | y | **T** | `em/electron_processes.cuh` |
| G4SeltzerBergerModel | y | **T** | `em/electron_processes.cuh`, `data/brems_data.cuh` |
| G4eBremsstrahlungRelModel | y | **T** | `em/brems_rel.cuh`. **Dispatched since P14c, and it was ported and unreachable before that.** `G4eBremsstrahlung::InitialiseEnergyLossProcess` splits at `min(SB high, 1 GeV)` and `G4RegionModels::SelectIndex` tests `e <= lowKineticEnergy[idx]`, so 1 GeV itself belongs to Seltzer-Berger and the split is a strict `>` everywhere in this port - the discrete cross section, the final-state sampling and the restricted radiative dE/dx of the e+- energy-loss table. What was missing beside the dispatch is that **the tabulated quantity is not the model**: `G4EmModelManager::FillDEDXVector`/`FillLambdaVector` fix `del = (xs_below/xs_above - 1)*elow` once per material from the ratio of the two models AT the boundary and carry `1 + del/E` above it (`em::model_boundary_del`). It is worth 2.0% of a 1 GeV electron's bremsstrahlung rate in water, 0.21% at 10 GeV, and exactly nothing at or below 1 GeV |
| G4ModifiedTsai | y | **T** | `em/electron_processes.cuh` |
| G4eeToTwoGammaModel | y | **T** | `em/annihilation.cuh` |
| G4UrbanMscModel | y | **T** | `em/urban_msc.cuh`, `data/urban_msc_tables.cuh`. The cross section is general across mass and charge and exact for all eight species dumped (`tests/test_urban_general.cu`, 41,952 points, 6.7e-16). **The stepping half is general too since P14b**: `ComputeTruePathLengthLimit`'s `fMinimal` branch with `facrange` 0.2, no lateral displacement and the `mass >= masslimite` distance estimate beside the electron's `fUseSafety` branch, `ComputeGeomPathLength`'s `currentKinEnergy < mass` test (it was `< electron_mass_c2`, right for the only species that reached it and a factor of 7300 out for an alpha), `SampleCosineTheta` and `SampleScattering` with the mass and the BARE charge the definition carries, and the `extremesmallstep` branch, which was missing on both paths and since P8e is live on both - `kLeptonExtremeSmallStep` is true, the lepton path passes `min(tlimitmin, lambdalimit)` off the tlimitmin the track carries, and the gate it moves by 0.0004 pGy is in 2.1.9. `tests/test_ion_msc.cu` against three new CSVs: transport mfp 6.9e-16 on 1,200 points, the step limit and both path conversions **exactly 0** on 750 rows, the randomised limit at 1.1 sigma on the 7 of 150 cells it is reached in, and the angle within 3.4 sigma at chi²/bin 2.18 over 300 cells x 400,000 draws with the lateral displacement exactly zero on both sides. The mean free path is **not tabulated** and that is Geant4's choice, not a shortcut - see 4.4. **`T` for the ion since P8e**, which was `V` for one package for a reason that was not the physics: `kUrbanIonMscWired` in `stepper.cuh` held the branch off because `transport_run.cu` - the one translation unit with all eighteen kernels - did not survive ptxas with it on (docs/RISK.md **V63**). With the engine split one unit per kernel it compiles, cheaper than the WentzelVI it replaces, and a transported ion is scattered by the model Geant4 gives it: docs/RISK.md **V65**, **V66** and section 2.1.9. `fUseDistanceToBoundary`/`fUseSafetyPlus` are still not transcribed, because option0 selects neither. **`Randomizetlimit`'s `G4RandGauss::shoot` (.hh:220) is `CLHEP::RandGaussQ` through `core/rand_gauss_q.cuh` since P17** on both step-limit branches: one uniform where `urban_gauss` drew a Box-Muller pair, asserted with the value off a tape in `tests/test_rand_gauss_q.cu` (docs/RISK.md V185). |
| G4WentzelVIModel | y | **T** | `em/wentzel_msc.cuh`. **Hadrons and muons get the displacement it returns since V1066; before, their narrow beams were too narrow.** **Hadrons and muons read their own 85-node table since V1056, and `test_wentzel_steps` holds limit, conversion and dividing angle to 11.1.1's model step by step.** **P14c wired it for e+- above `G4EmParameters::MscEnergyLimit()` = 100 MeV**, where `G4EmStandardPhysics::ConstructProcess` calls `msc2->SetLowEnergyLimit(MscEnergyLimit())` on the model it hands `ConstructElectronMscProcess`; `SelectIndex`'s `<=` puts 100 MeV itself on Urban, so `step_lepton`'s branch is a strict `>`, and `tests/test_electron_hi.cu` checks that against Geant4's own answer at the boundary. The step limit reads `G4VMscModel::xSectionTable` and not the model (4.4, and `em::WentzelLeptonTable` - 43 nodes on `BuildTableForModel`'s own grid holding `E^2 * CrossSectionPerVolume(..., 0.0, DBL_MAX)`, so at a cut of ZERO: docs/RISK.md V79), and this is the one path in the transport where the lateral displacement is non-zero, because `G4VMscModel::InitialiseParameters` sets `latDisplasment` from `LateralDisplacement()` for `abs(PDGEncoding) == 11` and from `MuHadLateralDisplacement()` - false - for everything `step_hadron` steps. Four `__device__ __noinline__` wrappers, because inlining it four more times killed ptxas: docs/RISK.md V81 - and the wrappers did not save it, so for one package the lepton branch shipped behind `em::kWentzelLeptonMscWired = false` with e+- stepped by Urban at every energy (docs/RISK.md V83). **`T` for e+- as well since P14d**, which was `V` for a reason that was not the physics, exactly as `kUrbanIonMscWired` was: the flag is `true`, the seventeen split units compile with it first time, and the second msc model costs `run_step_lepton` 448 bytes of stack frame (3040 -> 3488 B) at the same 255-register cap. B1's 6 MeV gamma gate and its 100 MeV electron row are IDENTICAL across the flag to every printed digit and every track-step - the branch is a strict `>` and neither beam reaches above it - and the 1 GeV electron row moves +0.201%, from -0.53% to -0.33% against a 1,000,000-event Geant4 reference. It does not close the row: docs/RISK.md **V95** and section 2.1.9 have what is left and which of the two candidates for it is already excluded. The STEPPING half has no Geant4 accessor that can be called in isolation - `ComputeGeomPathLength` and `ComputeTrueStepLength` mutate model state across calls and read a `G4Track` - so it is checked as properties (`tests/test_wentzel_msc.cu` blocks 1-3: the path conversion inverts, the geometric length never exceeds the true one, the limit is bounded, both scattering modes are reached). The single-scattering SAMPLER is checked as a distribution against `G4WentzelOKandVIxSection::SampleSingleScattering` **in this model's configuration of it**, which is not `G4CoulombScattering`'s: `ref/oracle/wentzel_msc_sample.csv`, 240 cells over (species, Z, energy, step fraction) at 400,000 draws each, worst 3.3σ on the accepted fraction, 3.2σ on `<1-cos>` and 2.01 χ²/bin, with the angular interval, `cosTetMaxElec`, the electron/nucleus split and the target mass `factD` is built from all bit-exact. That comparison is what docs/RISK.md **V47** - a dropped `1/(1 + z1*factD)` - had nothing to fail against; without it 52 of the 240 cells fail, to 118σ. Alpha is a dumped species because `uses_wentzel_msc` sends it here where Geant4 sends it to Urban (row above), so the substitution has an oracle of its own. **The lateral displacement's two `G4RandGauss::shoot(rndmEngine, 0.0, 1.0)` (.cc:658-659) are `CLHEP::RandGaussQ` since P17**, x from the first uniform and y from the second: two per sub-step where Urban's Box-Muller drew four, with the order and both values asserted off a tape in `tests/test_rand_gauss_q.cu` (docs/RISK.md V185). |
| G4WentzelOKandVIxSection | y | **T** | `em/wentzel_xs.cuh` |
| G4ScreeningMottCrossSection | y | **T** | `data/mott.hh` (the Mott/Rutherford ratio inside WentzelVI) |
| G4BraggModel | y | **T** | `em/bragg.cuh` |
| G4BraggIonModel | y | **T** | `em/bragg.cuh` |
| G4BetheBlochModel | y | **T** | `em/hadron_ionisation.cuh` |
| G4UniversalFluctuation | y | **T** | `em/fluctuation.cuh`. **Both `G4RandGauss::shoot` calls - `SampleFluctuations`' thick-absorber Gaussian (.cc:138) and `SampleGauss` (.hh:156) - are `CLHEP::RandGaussQ` through the shared `core/rand_gauss_q.cuh` since P17**, one uniform per trial where the port drew a Box-Muller pair; `tests/test_rand_gauss_q.cu` asserts the count and the value off a tape at both. `g4_gamma`'s internal normal is not a `G4RandGauss` site and keeps its Box-Muller bits; `g4_gamma` itself (Marsaglia-Tsang standing in for `CLHEP::RandGamma`'s GD) is refused by name in docs/RISK.md V185 |
| G4NuclearStopping / G4ICRU49NuclearStoppingModel | **opt** | **T** | `em/nuclear_stopping.cuh`. **The QBBC column was `y` and is wrong.** `G4EmStandardPhysics::ConstructProcess` builds the process only `if(param->MaxNIELEnergy() > 0.0)`, and `G4EmParameters::Initialise` sets `maxNIELEnergy = 0.0` - so `pnuc` is null and no species gets it. `ref/oracle/species_processes.csv`, one row per process on each species' own manager in the constructed QBBC, carries no `nuclearStopping` row for any particle. `/process/em/setMaxNIEL <E>` turns it on, which is why this is `opt`. `step_hadron` applied it unconditionally; `uses_nuclear_stopping` in `core/particle.cuh` is now the one place that decides, and it says no. |
| G4PSTARStopping, G4ASTARStopping, G4NISTStoppingData | y | **T** | `data/nist_stopping.hh` |
| G4SauterGavrilaAngularDistribution | y | **T** | `data/photoelectric_data.cuh` |
| G4MottData, G4SBBremTable | y | **T** | `data/mott.hh`, `data/brems_data.cuh` |
| G4IonFluctuations | y | **T** | `em/ion_fluctuation.cuh`, `data/yang_fluctuation.hh` - the alpha's and every ion's fluctuation model. Its `G4RandGauss::shoot` (.cc:149) is `CLHEP::RandGaussQ` through `core/rand_gauss_q.cuh` since P17 - one uniform per trial, asserted in `tests/test_rand_gauss_q.cu` - where it drew the Universal model's Box-Muller pair (docs/RISK.md V185) |
| G4Pow (powA / logX / expA) | y | **T** | `data/g4pow.hh` - Geant4's own expansions, not `std::pow` |
| G4ICRU73QOModel | y | **T** | `em/icru73qo.cuh`. In the dispatch, the range tables and now the transport: pi-, K-, pbar and mu- have kernels. The plumbing that was missing is done. **The charge-odd DOSE split P1 left open is CLOSED** (docs/RISK.md V46), and it was not this model. Example B1 at 200 MeV, 500,000 events a side (`ref/b1hadron/`), before and after: mu- +3.78% → **-0.073%** (24.7 → 0.49 sigma), pi- +5.01% → **+0.007%** (32.7 → 0.04), kaon- +9.52% → **+0.069%** (61.0 → 0.46), and mu+, pi+, kaon+ **bit-identical** at -0.34%, -0.17% and +0.18% (2.25, 1.16, 1.21 sigma). The port's own charge splits are now 4.09%, 5.24% and 9.74% against Geant4's 4.36%, 5.43% and 9.62%. The mechanism is `G4VEnergyLossProcess::AlongStepDoIt`'s long-step branch, which fires on every step at these energies and reads the RANGE table rather than the dE/dx table both sides kept comparing - and Geant4 interpolates that range table linearly for the second-registered member of every charge pair, because `G4EmBuilder` shares one `G4hBremsstrahlung` between the two and `G4MuBremsstrahlung`'s constructor calls `SetSpline(false)`. Every one of P1's exclusions holds; they all tested a value, and the defect was in an interpolation rule. `em::hadron_table_uses_spline` is the one place that decides. The charge-odd air anomaly this row carried (pbar 25% and K- 20% in one band in air) was the join of the two models that the table builder did not apply, closed by P52: docs/RISK.md V1043. |
| **G4CoulombScattering** | **y** | **V** | `em/coulomb_scattering.cuh`. The last EM process in QBBC's chain. Cross section per atom exact against `G4eCoulombScatteringModel::ComputeCrossSectionPerAtom` over 10 species x Z ∈ {1, 6, 8, 13, 26, 82} x 73 energies x 4 materials: **0** for e±, mu±, pi±, p, pbar and 5.5e-15 for K±, with the angular interval to 4.4e-16 and both `MinPrimaryEnergy` forms to 8e-15 (`tests/test_coulomb_scattering.cu`, `ref/oracle/coulomb_xs.csv`). 6098 rows agree on the process being OFF and none disagrees, so the material-dependent threshold is checked too. The same 1752 points are compared again at the **proton** cut, which is the cut the transport passes (docs/RISK.md V48), and the two agree to the last bit because the only quantity a cut can move here is `cosTetMaxElec`. `V` and not `T` because the discrete process needs a stepper hook and `stepper.cuh` is P7/P8's this phase; the device function and its call-site contract are ready. Two findings in the header: **there is no angular handover between msc and single scattering in option0** - `MscThetaLimit` is π, so both models' `cosThetaMin`/`cosThetaMax` are -1 and they cover the same range, separated only by energy (e±, 100 MeV) or by the table threshold (hadrons) - and the light hadrons get **no** explicit energy limit, so their table starts at `G4CoulombScattering::MinPrimaryEnergy`, which is material-dependent (0.87 MeV for a proton in air against 40.0 MeV for an electron). |
| **G4eCoulombScatteringModel** | **y** | **P** | same file. `ComputeCrossSectionPerAtom` and `MinPrimaryEnergy` exact; `SampleSingleScattering` statistically, 20,000 draws x 240 cells against `ref/oracle/coulomb_sample.csv`, worst chi²/bin 2.87 and every scattered fraction inside 5σ; and **`SampleSecondaries`' recoil exactly**, one row per real call in `ref/oracle/coulomb_recoil.csv` (75,000 calls, three passes on the recoil threshold), so the recoil energy, the primary's final energy, the local deposit, the threshold branch and the recoil ion's direction from momentum balance are compared point by point rather than statistically: worst 4.4e-16 on `trec`, 3.6e-16 on `finalT`, 0 on `edep`, 3.3e-15 on the ion direction. Geant4's own `min(trec, kinEnergy)` clamp fires there - for an **antiproton** only, since `SampleSecondaries`' `1 == iz && particle == theProton` exception keeps a proton from backscattering off hydrogen and a pbar is not in that test - and is checked on those rows. `P` for one refused sub-case: **`SelectIsotopeNumber`**. `SampleSecondaries` overrides the element's mean atomic mass with the sampled isotope's *nuclear* mass between the cross section and the sampler, and reproducing the draw needs per-element natural abundances - `data/natural_isotopes.hh` carries the nuclide set only, and `data::Material` has no isotope list. `coulomb_sample_secondaries` takes (Z, A, target mass) and `coulomb_refuse_isotope_selection` names what is missing. The element draw is by direct partial cross section rather than `G4EmElementSelector`'s table, as everywhere in this port. Two facts about the CUT are in docs/RISK.md V48: it is the **proton** production cut that reaches this model, not the electron one, and it changes nothing here because the electron-scattering channel it gates is closed at every energy - so `wentzel_electron_xs` and the sampler's electron branch are transcribed but not exercised through this process. |
| G4hCoulombScatteringModel | **n** | - | **The QBBC column was `y` and is wrong.** Nothing in 11.1.1 constructs it: `grep -rn "new G4hCoulombScatteringModel" source/` has no match, only `#include` lines in `G4EmStandardPhysicsWVI.cc` and `G4EmStandardPhysicsSS.cc`. Every species with the process - hadrons included - gets `G4eCoulombScatteringModel`, created inside `G4CoulombScattering::InitialiseProcess`. Dead code. |
| G4IonCoulombScatteringModel / G4IonCoulombCrossSection | **n** | - | reachable only through `G4EmBuilder::ConstructIonEmPhysicsSS`, which option0 never calls; `ConstructIonEmPhysics` (G4EmBuilder.cc:119-145) takes no `isWVI` argument and registers no `G4CoulombScattering` at all. So no ion in QBBC has single Coulomb scattering, and `ref/oracle/coulomb_limits.csv` carries a row per species saying so. |
| G4eIonisation, G4hIonisation, G4ionIonisation | y | **P** | process classes; their `AlongStepDoIt`, model selection, base-particle scaling and per-step effective charge are inlined in `stepper.cuh` and `em/hadron_range.cuh` rather than existing as classes. All three processes' model dispatch is complete: Bragg / BraggIon / ICRU73QO / BetheBloch / MuBetheBloch, chosen by process rather than by charge magnitude. **The e+- energy-loss TABLE is `G4LossTableBuilder`'s since P14c** - `em::RangeTable`, 85 nodes from 100 eV to 100 TeV, one per species, restricted dE/dx summed over `G4eIonisation` and `G4eBremsstrahlung` as `G4LossTableManager::BuildTables` sums them, with the range and inverse-range vectors built by the same integration the hadron tables use (4.3). Before that it was 128 linear bins of range alone, from 1 keV to 100 MeV, clamped at both ends: docs/RISK.md V64 and V77. `AlongStepDoIt` deposits the WHOLE continuous loss, which it did not until an energy balance on the device found the missing half (V82). **Muons, hadrons and ions draw from Geant4's lambda tables with its integral approach since P52** (`em/hadron_lambda.cuh`, the kept `mfpKinEnergy` included; docs/RISK.md V1040-V1042), and their dE/dx tables join the two models at the boundary as `FillDEDXVector` does (V1043). What was still `P` for a LEPTON until P44 (V351), beyond the class structure: `PostStepGetPhysicalInteractionLength`'s integral approach - the cached `preStepLambda` and `PostStepDoIt`'s rejection against the post-step lambda - so this port draws its delta-ray and bremsstrahlung interaction lengths from the models at the pre-step energy rather than from Geant4's lambda vectors. Refused by name and measured: docs/RISK.md V78. **And the loss itself is `AlongStepDoIt`'s SHAPE since P14d**, not only its total: `length*GetDEDXForScaledEnergy` first and the range inversion only when that exceeds `linLossLimit` = 0.01 of the kinetic energy (`G4VEnergyLossProcess.cc:811-835`), then the `finalT <= lowestKinEnergy` balance at `:913-917`. The port inverted the range on every step and guarded the result, which in a vacuum - where `range - step_len` is a no-op in double - took the WHOLE kinetic energy and killed every lepton on its first step (docs/RISK.md V84, closed by **V96**). `em::kLinearLossLimit` is a lepton constant because `G4ionIonisation` sets 0.02; `step_hadron` has had this structure since it was written and is measurably untouched by the change. The 6 MeV gamma gate moved -0.0710 +/- 0.0045 pGy on five seeds, 0.0166%. |
| G4eMultipleScattering, G4hMultipleScattering | y | **P** | `G4VMultipleScattering::AlongStepDoIt` is inlined, the class is not. `G4hMultipleScattering` defaults to **Urban**, and `G4EmBuilder::ConstructIonEmPhysics` gives alpha, He3, deuteron, triton and GenericIon a fresh one with no model set - so every ion scatters by Urban in Geant4, and only the light hadrons and muons get WentzelVI. Since P14b so does every ion here. What the process itself contributes beyond the model is `G4EmTableUtil::PrepareMscProcess`, and its one decision is that **the step limit type, `facrange` and the lateral-displacement flag are chosen by the PARTICLE and not by the model**: `part.GetPDGMass() > CLHEP::MeV` takes `MscMuHadStepLimitType` (`fMinimal`), `MscMuHadRangeFactor` (0.2) and `MuHadLateralDisplacement` (false), and `G4VMscModel::InitialiseParameters` makes the same split on `abs(PDGEncoding) == 11`. A proton's WentzelVI and an alpha's Urban therefore share all three. `P` for the `AlongStepDoIt` displacement-relocation branch: `msc_displace` in `stepper.cuh`, for a lepton and, since V1066, for a hadron or muon (WentzelVI returns a displacement with the flag off too; an ion's Urban does not). |
| G4ComptonScattering, G4GammaConversion, G4PhotoElectricEffect | y | **P** | the discrete-process bookkeeping is inlined in `stepper.cuh` |
| G4GammaGeneralProcess (`physics_lists/constructors/electromagnetic`; `G4EmStandardPhysics`'s constructor sets `SetGeneralProcessActive(true)`, so it is QBBC's photon) | y | **T** | `step_gamma` (`physics/stepper.cuh`) with `had::` in `hadronic/emextra_wiring.cuh`: ONE summed total, one length uniform, one selection uniform, and `TotalCrossSectionPerVolume`'s four zones (`had::gamma_general_zone`). Transcribed: what each zone sums - **Rayleigh in zones 0 and 1 only since P21** (`em::gamma_macroscopic_xs`'s `general_process`, from `minEEEnergy` = `em::gamma_general_min_ee` up: 0 Rayleigh scatters in 40,000,000 first interactions at 1.5 MeV in water and in bone in the running Geant4, where its share would be 17,293 and 30,846, and 0 in a million in this port's stepper; docs/RISK.md V208, V223) - and photonNuclear in zones 2 and 3 (P19, V207) - and **zone 2's photo-nuclear share as table 9 since P21**, `(sigConv + sigComp + sigPE)/sum` at the 51 nodes of `G4PhysicsLogVector(minEEEnergy, minMMEnergy, 50, false)`, 1.0 where sigN is 0, read linearly (`had::GammaGeneralTable9`; V209, V224). **Since P26 every table is read**: the zone totals (0, 2, 6, 10) and the EM fractions (1, 3, 4, 7, 8, 11-13) built as `BuildPhysicsTable` builds them from the sub-processes' own lambda and prim vectors (`em/em_lambda_table.cuh`, `host::build_gamma_general_host_tables`), all 2,344 nodes and 2,464 interpolated values Geant4's to 6e-16 (`tests/test_gamma_general_tables.cu`), read by `had::gamma_general_read` and walked by `had::gamma_general_select`; up to 0.57% from the models in zone 0, 0.38% at 1.2 MeV, 0.93% across the resonance (docs/RISK.md V245, V246). `G4GPU_GAMMA_GENERAL_TABLES=0` keeps the models and P21's table 9 |
| G4KleinNishinaModel | opt | - | polarised Compton only |
| G4BetheHeitlerModel, G4BetheHeitler5DModel | opt | - | not the default conversion model |
| G4PEEffectFluoModel | opt | - | Livermore is the default photoelectric model |
| G4XrayRayleighModel | opt | - | Livermore is the default Rayleigh model |
| **G4UrbanFluctuation** | **y** | **V** | `em/fluctuation.cuh`, `sample_fluctuation`: eIoni, hIoni and muIoni, because `G4EmStandardPhysics`'s constructor sets `fUrbanFluctuation` over `G4EmParameters`' default (V929). `test_loss_fluct` compares it with the processes' own models draw by draw, 20,576 losses, worst 3e-14 |
| G4LossFluctuationDummy | opt | - | |
| G4GoudsmitSaundersonMscModel, G4GoudsmitSaundersonTable, G4GSMottCorrection, G4GSPWACorrections | opt | - | EM opt3/opt4 |
| G4LindhardSorensenIonModel, G4LindhardSorensenData | opt | - | ion physics variants |
| G4AtimaEnergyLossModel, G4AtimaFluctuations | opt | - | |
| G4BetheBlochIonGasModel, G4BraggIonGasModel | opt | - | gaseous-detector variants |
| G4PAIModel, G4PAIPhotModel, G4PAIxSection, G4PAIySection, G4PAIModelData, G4PAIPhotData, G4InitXscPAI | opt | - | PAI energy loss, 7 classes |
| G4eDPWACoulombScatteringModel, G4eDPWAElasticDCS, G4eSingleCoulombScatteringModel, G4IonCoulombScatteringModel, G4IonCoulombCrossSection | opt | - | |
| G4WentzelVIRelModel, G4WentzelVIRelXSection | opt | - | relativistic WentzelVI |
| G4eBremParametrizedModel, G4DipBustGenerator | opt | - | |
| G4eplusTo2GammaOKVIModel, G4eplusTo3GammaOKVIModel | opt | - | |
| G4DeltaAngle, G4DeltaAngleFreeScat | opt | - | only reached with atomic deexcitation on; the standard models sample their own delta direction, which **is** ported |
| G4ESTARStopping, G4WaterStopping, G4IonICRU73Data | opt | - | |
| G4EmStandUtil | y | - | a factory; its one decision (which fluctuation model) is the finding below |

### 1.2 lowenergy/ (117 headers)

| Geant4 class | QBBC | | Where |
|---|:--:|:--:|---|
| G4LivermorePhotoElectricModel | y | **T** | `data/photoelectric_data.cuh` (EPICS2017) |
| G4LivermoreRayleighModel + G4RayleighScattering | y | **T** | `data/rayleigh_data.cuh`. Under `G4GammaGeneralProcess` - QBBC's photon - it is in the sum of zones 0 and 1 only, below 2 m_e, as `BuildPhysicsTable` sums it; with the general process off, or with no hadronic wiring (`b1_gpu_sched`), at every energy (P21, docs/RISK.md V223) |
| G4RayleighAngularGenerator | y | **T** | `data/rayleigh_angular_tables.cuh` |
| **G4UAtomicDeexcitation, G4AtomicTransitionManager, G4FluoData, G4AugerData, G4ShellData, G4AtomicShell** | **y** | **-** | fluorescence and Auger. `G4EmBuilder` constructs `G4UAtomicDeexcitation` unconditionally; whether it *emits* depends on the deexcitation flags, off by default in QBBC. Not ported. |
| the other ~105: Penelope (14), MicroElec (11), ecpssr/PIXE (13), polarized Livermore (4), G4IonParametrisedLossModel and its scaling, G4hICRU49*, G4hZiegler1985*, interpolation helpers | n/opt | - | none are in QBBC's chain |

### 1.3 muons/ (14 headers)

| Geant4 class | QBBC | | Where |
|---|:--:|:--:|---|
| G4MuBetheBlochModel | y | **T** | `em/hadron_ionisation.cuh` (`tests/test_muon.cu`). mu± are transported. The model was exact all along; what was not was the *dispatch* - `hadron_ioni_dedx` did not forward the shell tables to it, so the muon's range table and every transported dE/dx lacked the shell correction and `G4EmCorrections::HighOrderCorrections`. Since the high-order term is charge-odd (Barkas ~ z³), the port gave mu+ and mu- a bit-identical B1 dose where Geant4 separates them by 4.36% (re-measured at 500,000 events; the 4.6% first quoted was a 20,000-event figure). Fixed; mu+ dE/dx 6.397% → 0.861%, mu- 10.176% → 2.209%, and the port now separates its two muons by 0.223%. What it did **not** fix is the reference's 4.36%, and the 0.223% it left was the *wrong* answer for a different reason: the reference's own range table for a mu- is interpolated linearly, so its transported loss is not the integral of its own dE/dx. Closed in docs/RISK.md V46 - the port's two muons now differ by 4.09% and its mu- agrees with Geant4 to 0.073%. docs/RISK.md V38 and V46. **P46: the delta ray is this model's too** - until then the transport drew a muon's delta rays from G4BetheBlochModel's rate and spectrum (`hadron_delta_xs`, `sample_delta_for_definition`), without Kokoulin's radiative correction: the rate -0.19% at 100 MeV to -1.42% at 10 GeV in water, the bulk of P27's muon deficit. `SampleSecondaries` is `em::sample_mu_bethe_bloch_delta` (`em/hadron_delta.cuh`), replayed deviate for deviate against QBBC's own model on 2,000 calls in `tests/test_mu_radiative.cu` (energies to 0, directions to 2e-16); the transport's rate is the model's to 1.6e-9 on 488 points (RISK V346-V347). |
| G4MuBremsstrahlungModel | y | **T** | `em/muon_radiative.cuh`. dE/dx and cross section per volume, exact; `SampleSecondaries` with `G4ModifiedMephi` since P46 (`em::sample_mu_brem`), replayed deviate for deviate against QBBC's model on 1,400 calls (`tests/test_mu_radiative.cu`: energies 5e-15, directions 2e-15) and drawn as a discrete process in `step_hadron` (RISK V347). |
| G4MuPairProductionModel | y | **T** | `em/muon_radiative.cuh`. dE/dx and cross section per volume, exact; since P46 the sampling tables (`MakeSamplingTables`, the five `zdat` elements x 21 energies x 1,001 nodes, equal to Geant4's G4ElementData BIT FOR BIT), `FindScaledEnergy` on G4Physics2DVector's `Value`/`FindLinearX`, and `SampleSecondaries` with the pair's directions, replayed deviate for deviate on 1,400 calls (energies 1e-16, directions 3e-16). The table rides in `em::HadronRangeTable::mu_pair` (841 kB). |
| G4MuIonisation, G4MuMultipleScattering | y | **T** | mu± have their own dE/dx and range tables on Geant4's grid, with the flat 200 keV model boundary and G4MuBetheBlochModel above it, a kernel each (`kSpeciesMuonMinus`, `kSpeciesMuonPlus`) and the gun accepting them. |
| **G4MuBremsstrahlung, G4MuPairProduction** | **y** | **T** | **Wired since P46** (RISK V346-V348): both drawn in `step_hadron` for mu+- as discrete processes after muIoni and before CoulombScat (the manager's order), the photon cut for the brem and the POSITRON cut for the pair, the element by the partial cross sections at the energy and one uniform (G4EmElementSelector draws the same uniform against its table: 21 of 1,400 pair draws and 1 of 1,400 brem draws pick the other element on the same deviate), the rate the model's at the pre-step energy - the port's convention for every discrete EM process (V78), and for muPairProd Geant4's lambda table sits up to 38% below the model near its 850 MeV first node (at 1 GeV) and 0.5% below at 10 GeV. The sub-cut losses stay out of the range table: 4.25e-10 MeV/mm for the brem in water (2.5e-9 of the total), exactly zero for the pair. At 10 GeV in B1's water the two carry 0.13% of the trapezoid's dose (Geant4's tape). **G4hBremsstrahlung, G4hPairProduction (1.4) remain P**: the same two models with the hadron's differential cross section, and the sampler above takes a mass, but they are not wired for pi+-, K+-, p, pbar - not P46's. The history: The **discrete** radiative processes, and the one gap the muon's transport makes reachable. `step_hadron` samples no discrete radiative interaction for any species, and the range table is ionisation only (`hadron_total_dedx`). Measured, in `G4_WATER`, from `ref/oracle/muon_models.csv` and `hadron_radiative.csv`: the omitted *continuous* restricted share of dE/dx for mu- is 5e-5 at 1.6 GeV, 3.6e-4 at 10 GeV and 2.7e-3 at 100 TeV - below every tolerance in the port. The omitted *discrete* process is the one that matters: mu- at 1 GeV has a 649 m brem and 1.8 km pair mean free path against a 6 m range (P ~ 1%), and at 10 GeV an 86 m pair mean free path against a 58 m range (P ~ 0.8). So a muon above about 10 GeV in water is transported without its dominant loss channel. For pi± the brem mean free path is 1.8e6 mm at 200 MeV and pair production does not start until max(850 MeV, 8m) = 1.12 GeV; for the proton, 7.5 GeV. **Pre-existing** - the proton has carried `hBrems`/`hPairProd` unwired since it was transported - and not P1's to close: what is missing is two `SampleSecondaries`, which is physics. See docs/RISK.md. |
| G4ModifiedMephi | y | **T** | `em::modified_mephi_cos_theta` (`em/muon_radiative.cuh`, P46): `SampleCosTheta`, `SampleDirection` and `SamplePairDirections` inside the two muon samplers, held by their tape (`tests/test_mu_radiative.cu`) |
| G4ePairProduction, G4MuonToMuonPairProduction, G4MuonToMuonPairProductionModel | y | - | |
| G4EnergyLossForExtrapolator, G4TablesForExtrapolator, G4ErrorEnergyLoss | n | - | error propagation, not transport |

### 1.4 highenergy/ (23 headers)

| Geant4 class | QBBC | | Where |
|---|:--:|:--:|---|
| G4hBremsstrahlungModel | y | **T** | `em/muon_radiative.cuh` (`tests/test_hadron_radiative.cu`, `test_em_sampling.cu`) |
| G4hPairProductionModel | y | **T** | `em/muon_radiative.cuh`, one sampling table for each of the pion, the kaon and the proton |
| G4hBremsstrahlung, G4hPairProduction | y | **T** | in `step_hadron` for pi+-, K+-, p and pbar since P53 (RISK V1072): the losses below the cuts in the dE/dx table (pairs only where the positron cut is above 2.04 MeV), the photons and pairs above them drawn |
| G4AnnihiToMuPair, G4GammaConversionToMuons, G4eeToHadrons + G4eeCrossSections + 6 `G4ee*Model` + G4Vee2hadrons | y | - | registered by `G4EmExtraPhysics`; 11 classes, none ported |
| G4BetheBlochNoDeltaModel, G4BraggNoDeltaModel, G4ICRU73NoDeltaModel | opt | - | |
| G4hhIonisation, G4mplIonisation + 2 models | n | - | monopoles |

### 1.5 xrays/ (18 headers)

| Geant4 class | QBBC | | |
|---|:--:|:--:|---|
| **G4SynchrotronRadiation** | **y** | **-** | registered by `G4EmExtraPhysics`. Inert here anyway - this port has no magnetic field. |
| G4SynchrotronRadiationInMat | n | - | |
| G4Cerenkov, G4Scintillation, G4ScintillationTrackInformation | n | - | optical; QBBC has no `G4OpticalPhysics` |
| the 12 transition-radiation classes (G4*XTRadiator, G4XTR*Model, G4VXTRenergyLoss, ...) | n | - | |

### 1.6 utils/ (47 headers) - framework, not processes

Ported as behaviour rather than as classes: `G4EmParameters` (the defaults that differ between
leptons and hadrons - `finalRange`, `facrange`, `LateralDisplacement`, `mscStepLimit`, the
lowest-energy floors), `G4EmCorrections` (`em/em_corrections.cuh`), `G4ionEffectiveCharge`
(`tests/test_ion_charge.cu`), `G4VEnergyLossProcess::AlongStepDoIt` and
`G4VMultipleScattering::AlongStepDoIt` (inlined in `stepper.cuh` in Geant4's order),
`G4LossTableBuilder`/`G4LossTableManager` range-table construction, `G4VRangeToEnergyConverter`
(`data/production_cuts.cuh`). `G4EmCalculator` is used only to *drive the oracle*, never in
transport.

Not ported: `G4VAtomicDeexcitation`, `G4EmBiasingManager`, `G4EmSaturation`, `G4ElectronIonPair`,
`G4NIELCalculator`, `G4TransportationWithMsc`, `G4EmConfigurator`, `G4EmMultiModel`,
all messengers. `G4EmElementSelector` is `em/em_element_selector.cuh`, one per model that has one in Geant4
(docs/RISK.md V1050, V1051).

### 1.7 polarisation/ (24), adjoint/ (24), pii/ (10), dna/ (212)

**Nothing ported, and nothing in QBBC.** 270 headers. Polarised EM needs Stokes vectors the
track store does not carry; adjoint is reverse Monte Carlo; PIXE and Geant4-DNA are separate
physics lists.

---

## 2. hadronic/

**1 component of 1235 headers.** The honest summary is that this tree is where the port ends.

### 2.1 What is ported

| Geant4 class | | Where |
|---|:--:|---|
| G4ComponentBarNucleonNucleusXsc | **P** | `hadronic/barashenkov_xs.cuh` |
| G4PiData (the interpolation it calls) | **T** | same |
| G4BarashenkovData (the tables) | **T** | `data/barashenkov.hh`, 17 elements, 776 points |
| G4NuclearRadii (all 7 radii + both CoulombFactor) | **V** | `hadronic/xs/nuclear_radii.cuh` |
| G4NucleiPropertiesTableAME12 / G4NucleiProperties | **V** | `data/nuclei_mass_ame12.hh`, all four levels since P24 (AME2012 3,353, theoretical 8,979, Z==A / Z==0 / Weizsaecker); 49,225 nuclides exact (docs/RISK.md V238) |
| G4PhysicsVector / LogVector / LinearVector (evaluation) | **V** | `hadronic/xs/physics_vector.cuh` |
| G4HadronNucleonXsc (PDG, NS, all three Kaon* forms, **HyperonNucleonXscNS**, **SCBMesonNucleonXscNS**) | **V** | `hadronic/xs/hadron_nucleon_xsc.cuh`. The hyperon branch was added by **P11c**, because QBBC gives FTFP a lambda beam from 3 GeV and an anti-lambda beam at every energy (`ftf_windows.csv`) and the model asks this class for its cross sections: without it six points of FTFP's 96-point generality sweep could not run. It is a coefficient per \|PDG\| - 0.88, 0.76, 0.64 for one, two and three strange quarks, and six more for the charm and bottom hyperons - applied to the PROTON's `HadronNucleonXscNS`, scaling total, elastic AND inelastic. `had_hnxsc.csv` gained ten hyperons x two nucleons x every energy already scanned, and `test_ftf_model.cu` compares the `Dispatch` rows. *(P23b: `SCBMesonNucleonXscNS` is written too - the same shape on the PI+'s `HadronNucleonXscNS`, Coulomb factor included, for D, Ds, B, Bs, Bc, eta, eta', etac and J/psi - and "which no QBBC beam reaches" was wrong: `BuildBCHadronsFTFP_BERT` gives every b/c meson of `sBCHadrons` a Glauber-Gribov inelastic and elastic process (`strange_scope.csv`). Nothing in the dispatcher is refused any more. `tests/test_strange.cu` compares the dispatcher for every hyperon, anti-hyperon, b/c hadron and K0S/K0L on both nucleons, 93,600 values at 0.000e+00; docs/RISK.md V228)* |
| G4ComponentGGHadronNucleusXsc | **V** | `hadronic/xs/gg_hadron_nucleus_xsc.cuh`. *(P23b: also for every species QBBC gives it that P2's grid left out - K0S, K0L, the six hyperons and six anti-hyperons of `G4HadParticles`, and the thirty b/c hadrons: all five outputs over P2's `had_ggcomp.csv` energy grid, Z = 1-92 for the strange ones and twelve elements for the b/c ones, 939,360 values at 0.000e+00 in `tests/test_strange.cu`. The registered `G4CrossSectionInelastic`/`G4CrossSectionElastic` of each species return this component bare - `strange_scope_xs.csv`, 1,848 points per channel, equal to the last bit - and the port's G4double-A element overloads match the registered processes at H, C, O, Al, Fe and Pb, 3,696 values at 0. docs/RISK.md V226, V228)* |
| G4ComponentGGNuclNuclXsc | **V** | `hadronic/xs/gg_nucl_nucl_xsc.cuh` |
| G4UPiNuclearCrossSection | **V** | `hadronic/xs/upi_nuclear_xs.cuh`, `data/upi_nuclear.hh` |
| G4BGGNucleonElasticXS | **V** | `hadronic/xs/bgg_nucleon_xs.cuh` |
| G4BGGNucleonInelasticXS | **V** | same |
| G4BGGPionElasticXS | **V** | `hadronic/xs/bgg_pion_xs.cuh` |
| G4BGGPionInelasticXS | **V** | same |
| G4IsotopeList (amin/amax/aeff) | **T** | `data/isotope_list.hh` |
| G4PhysicsVector::Retrieve (the G4PARTICLEXS format) | **T** | `data/particlexs_data.cuh` |
| G4ParticleInelasticXS (p, d, t, He3, alpha) | **V** | `hadronic/xs/particlexs.cuh` |
| G4NeutronInelasticXS | **V** | same |
| G4NeutronElasticXS | **V** | same |
| G4NeutronCaptureXS | **V** | same |
| G4GammaNuclearXS | **P** | same - below 130 MeV only, see below |
| G4NeutronGeneralProcess (its five tables and grid) | **V** | `hadronic/xs/neutron_general_xs.cuh` |
| G4CrossSectionDataStore (ComputeCrossSection, SampleZandA) | **V** | `hadronic/xs/sample_za.cuh` |
| G4HadXSHelper::FillPeaksStructure | **V** | checked in `tests/test_particlexs.cu`; P5 owns the port |
| G4ComponentSAIDTotalXS | **-** | not reachable - see below |
| G4ComponentAntiNuclNuclearXS | **V** | P23c: `hadronic/xs/anti_nucl_nuclear_xs.cuh`. Total, inelastic, elastic and both anti-nucleon-nucleon cross sections for pbar, nbar, anti-d, anti-t, anti-He3, anti-alpha on the elements of B1's four materials, 1 keV-100 TeV: 8,658 points, 0.0 difference (`test_anti_nucleon`, `anti_xs.csv`). It was refused by name since P2 on the claim that QBBC never registers "AntiAGlauber"; it does, for hadElastic and the inelastic process of all six (docs/RISK.md V251) |
| G4NeutronGeneralProcess | **P** | `hadronic/neutron_general_xs.cuh`, `hadronic/neutron_wiring.cuh` and `step_neutral` in `physics/stepper.cuh`. **WIRED END TO END SINCE P8d - see 2.1.8**, and `P` rather than `T` for exactly one reason: the inelastic sub-process is selectable and has no final state, so it is refused by name (`HadronicRefusal::kNeutronInelastic`) with the kinetic energy it costs. `EnableNeutronGeneralProcess` is 1 in 11.1.1, so a neutron has one discrete interaction length over elastic + inelastic + capture summed and picks the sub-process from cumulative partials afterwards, and `G4NeutronTrackingCut::ConstructProcess` returns early so the 10 us cut lives inside it. Ported: the grid `PreparePhysicsTable` builds (400 log bins 1 keV - 20 MeV, 70 more to 100 TeV, **linear** interpolation - the spline flag is `false`), the `G4PhysicsVector::LogVectorValue` lookup, the sub-process choice including the **order swap** either side of 20 MeV, the time cut with its energy half correctly inert, the tables on the device per material, and the elastic (P5) and capture (P7) final states. `Upload` still refuses a table that arrives without its final states; what it checks is now the two sub-process data sets and the level scheme rather than the table itself. |

Nucleon-nucleus total, inelastic and elastic, Z = 2..92, 14 MeV - 1 TeV, protons and neutrons,
agreeing with Geant4 to **2e-15 over 10,738 points** (`tests/test_nucleon_xs.cu`).

`P` and not `T` because it is a *cross section with no process attached to it* - nothing calls
it during transport yet - and because `G4BGGNucleonElasticXS` has three branches this does not
cover, each refused loudly in the file header rather than approximated:

- **Z = 1** -> `G4HadronNucleonXsc::HadronNucleonXscNS`, x 1.0115. A different 436-line
  parameterisation, not a limiting case of this one. Matters most for water.
- **below 14 MeV** -> the Coulomb-barrier form.
- **above 91 GeV** -> Glauber-Gribov.

**Those three branches are now complete**, in `hadronic/xs/bgg_nucleon_xs.cuh`, which sits
above `barashenkov_xs.cuh` and calls it for the middle band. The file header of
`barashenkov_xs.cuh` still refuses them because *that file* still does not have them; the class
Geant4 puts above it does. `tests/test_hadronic_xs.cu` compares all four BGG data sets end to
end over Z = 1..92 and 1 keV to 100 TeV.

#### 2.1.1 P2 - the hadronic cross sections (added by the P2 branch)

**1,109,871 points against Geant4 11.1.1 at 1e-12 relative**, two tests:

| test | oracle | points | worst |
|---|---|--:|--:|
| `tests/test_hadronic_xs.cu` | `had_radii`, `had_masses`, `had_coulomb`, `had_hnxsc`, `had_ggcomp`, `had_bgg` | 906,700 | 2.0e-15 |
| `tests/test_particlexs.cu` | `had_particlexs`, `had_particlexs_iso`, `had_neutron_general`, `had_matelem`, `had_xspeaks` | 203,171 | **0** (bit-exact) |

Of the 33 comparison buckets, **29 read 0.000e+00** - all 3,279 AME2012 masses, all three
Coulomb factors, all six `G4HadronNucleonXsc` entry points for eleven projectiles, both
Glauber-Gribov components in all five columns, `G4UPiNuclearCrossSection`, both BGG pion
classes, all five G4PARTICLEXS data sets element and isotope, all five neutron-general tables
with their 9,415 grid nodes, and `G4HadXSHelper`'s peak structure. The four that do not:

| bucket | worst | what it is |
|---|--:|---|
| `RadiusNNGG`, `RadiusHNGG`, `RadiusKNGG`, `RadiusCB` | 2.1e-16 - 3.5e-16 | one ulp; these four multiply `G4Pow::Z13(A)` by an exponential where the others do not |
| `BGGNucleonElasticXS` | 2.0e-15 | `barashenkov_xs.cuh`'s own pre-existing residual - `tests/test_nucleon_xs.cu` reports the same 2e-15 over its 10,738 points |
| `BGGNucleonInelasticXS` | 8.6e-16 | the same |

Bit-exactness took three fixes, all of them constants and none of them physics; see docs/RISK.md
V44.

**V and not T** for all of it, for the same reason `barashenkov_xs.cuh` is: these are cross
sections with no process attached. P5 and P8 wire them.

**`G4GammaNuclearXS` is P.** Below its data files' top energy - 130 MeV for most elements -
element and isotope are exact. Above it, and for hydrogen at any energy, Geant4 needs
`G4PhotoNuclearCrossSection`, the 1821-line CHIPS parameterisation, which is not ported; the
transition region between the table top and 150 MeV needs it too, because it is a straight line
to `xs150[Z]` = CHIPS at 150 MeV. Refused by name (`XsRefusal::kPhotoNuclearCrossSection`) at
the point it would have been needed. 1,128 of the test's element points and 760 of its isotope
points land in that gap and are counted as refusals rather than passes.

*(P13: NOT any more. `xs/chips_photonuclear.cuh` IS that parameterisation - bit-exact over
10,918 points against `emextra_photonuc.csv` - and `pxs_element_xs` / `pxs_iso_xs`' gamma arms
now evaluate all four branches that used to refuse, including the `coeff[Z][A-amin[Z]]`
continuity factor Z <= 2 gets above 10 GeV. See section 2.1.14. The refusal survives only for a
Z outside 1..98, where this port has no NIST mean atomic mass. The 1,128 and 760 are the count
before that, and this paragraph is left standing because it is what the gap was.)*

**`G4HadronNucleonXsc` is P** for two branches nothing in QBBC reaches: `HyperonNucleonXscNS`
(s/c/b hyperons) and `SCBMesonNucleonXscNS` (s/c/b mesons). Both are refused by name.
*(P11c wrote the first and P23b the second, and both ARE reached: QBBC gives every hyperon,
anti-hyperon, neutral kaon and b/c hadron of `G4HadParticles` an inelastic and an elastic process
on the bare Glauber-Gribov component - measured, `ref/oracle/strange_scope_xs.csv`, the registered
processes equal to the component at all 1,848 points. `tests/test_strange.cu` compares the
component's five outputs for all 44 such species, 939,360 values, every one at 0.000e+00.
`G4HadronNucleonXsc` is **V**; docs/RISK.md V226, V228.)*
`G4NucleiProperties` is **V**, all four levels, ONE copy (P24, docs/RISK.md V238). Until P24 this
file's `data/nuclei_mass_ame12.hh` carried only the particle-table masses and its own AME2012
transcription and returned zero past it, so the stepper refused GenericIons past the AME edge
(`kIonWithoutNuclide`, 1 to 9 per ion beam) while P3's `deexcitation/nuclear_masses.cuh` had all
four levels and a second AME2012 copy. The two AME copies were identical entry for entry; P2's
is gone, P3's four levels live in `data/nuclei_mass_ame12.hh`, and `deex::` re-exports them.
`had_masses.csv` still holds all 3,279 `IsInStableTable` nuclides to the last bit with the
membership sets equal in both directions, and `nuclei_mass_levels.csv`
(ref/dump/dump_nuclei_mass.cc) holds `GetNuclearMass`, `GetBindingEnergy` and the LEVEL Geant4
chose over every 1 <= A <= 400, 0 <= Z <= min(A, 150) - 49,225 nuclides: 6 particle-table, 3,273
AME2012, 5,797 theoretical, 148 Z==A, 399 Z==0, 39,602 formula - exactly, worst 0, with
Geant4's own `GetIonMass` equal to its `GetNuclearMass` on every row. What is still refused is
what Geant4 itself answers with zero: Z > A, A < 1.

**`G4ComponentSAIDTotalXS` is not reachable and no `G4SAIDDATA` reader is needed.** Checked
rather than assumed: in the whole 11.1.1 source tree the class is *mentioned* in exactly one
place outside its own two files - an `#include` at line 47 of `G4BGGNucleonInelasticXS.cc` -
and never constructed. Nothing in `physics_lists` names it. `G4SAIDXSDATA` is read only by
`G4ComponentSAIDTotalXS.cc` itself.

**`G4HadronicProcess` does not tabulate the cross section.** It holds no `G4PhysicsVector` and
no `G4PhysicsTable` of it - grep the header and the source, there are none -
`PostStepGetPhysicalInteractionLength` calls `UpdateCrossSectionAndMFP`, and every arm of that
ends in `theCrossSectionDataStore->ComputeCrossSection(dp, currentMat)`. So for a charged
hadron the transport evaluates the model, not a table: the exact opposite of the neutron
(section 2.1.2) and of every EM process.

What `BuildPhysicsTable` does build, when the integral method is on
(`EnableIntegralInelasticXS` and `EnableIntegralElasticXS` both default true) and the particle
is charged, is the *shape* of the cross section per material: `G4HadXSHelper::FillPeaksStructure`
scans `nbin = G4lrint(log(emax/emin)*10/log(10))` points - ten per decade - from the process's
`minKinEnergy` (1 MeV, a private member with no getter) to 100 TeV and records up to three peak
energies and two dip energies. `UpdateCrossSectionAndMFP` uses them only to decide whether the
cached cross section may be reused, with `lambdaFactor = 0.8`. `fXSType` is `fHadTwoPeaks` for
pi+-, pi- and protons, `fHadOnePeak` for K+, and increasing/decreasing by charge otherwise.
`ref/oracle/had_xspeaks.csv` carries those five energies per material for protonInelastic,
hadElastic on a proton, and pi+-Inelastic; P5 owns using them.

The protonInelastic rows are **checked**, and they are the strongest single check in this
package. A peak energy is where a ten-per-decade scan of the *material-level* cross section
stops rising over 1 MeV to 100 TeV, so it is a nonlinear functional of ~800 evaluations: one
wrong point anywhere moves it, a uniform scale error does not move it at all, and it cannot be
right by accident. It is also the only end-to-end check here - element cross sections, atom
densities, the `max(xs, 0)` and the accumulation order at once. 35 points, seven materials by
five energies, all bit-exact. Only protonInelastic is reachable from `tests/test_particlexs.cu`
because QBBC gives that process exactly one data set, `G4ParticleInelasticXS`
(`G4HadronInelasticQBBC.cc:153`); the other three processes are BGG classes.

#### 2.1.2 THE NEUTRON GRID

`ref/oracle/hadronic_params.csv` says `EnableNeutronGeneralProcess = 1`, so a neutron in QBBC
has ONE discrete process. `G4NeutronGeneralProcess` builds a combined per-material table and
the transport reads that, not the three data sets:

*(P8d: the sentence below that attributes the flag to `G4HadronInelasticQBBC::ConstructProcess`
is wrong - the CONSTRUCTOR sets it, and the difference is a whole stage-1 configuration. See
2.1.8 and docs/RISK.md V60. The grid, the node counts and everything else in this section stand.)*

| table | grid | contents |
|--:|---|---|
| 0 | 401 nodes, 1 keV - 20 MeV | `sigEl + sigInel + sigCap`, macroscopic, 1/mm |
| 1 | same | `sigEl / sum` |
| 2 | same | `(sigEl + sigInel) / sum` |
| 3 | 71 nodes, 20 MeV - 100 TeV | `sigEl + sigInel` (capture is exactly zero there) |
| 4 | same | `sigInel / sum` |

The node counts are the load-bearing part: `nLowE = 100*G4lrint(log10(20 MeV / 1 keV))` is
`100*lrint(4.301) = 400` **bins** over 4.301 decades - 93 per decade, not 100 - and
`nHighE = 10*G4lrint(log10(100 TeV / 20 MeV)) = 10*lrint(6.699) = 70`. Reading the 100 and the
10 as bins-per-decade gives 431 and 67 nodes, which leaves both ends exact and moves every
interior node. `tests/test_particlexs.cu` compares the 9,415 node energies as well as the 6,608
values, and asserts 401 + 71 on the arithmetic as well, so it fails even if a future dumper
drops the grid column. This is docs/RISK.md V5 applied before a number was compared.

The oracle for it is the process's own `StorePhysicsTable` output, read back in binary
(`ref/dump/dump_hadronic_xs.cc`) - Geant4's `binVector`, not a second implementation of the
same arithmetic that could be wrong the same way.

`fTimeLimit = 10 us` lives in this process too: `G4NeutronTrackingCut::ConstructProcess`
returns immediately when a `G4NeutronGeneralProcess` exists, so QBBC's neutron time cut is that
member and not a `G4NeutronKiller`. Carried as a constant in `neutron_general_xs.cuh` for
P1/P8, which is where the row above says `G4NeutronTrackingCut` is absent.

#### 2.1.3 de_excitation - the shared tail of every inelastic model (P3)

`G4ExcitationHandler` and everything 11.1.1's defaults dispatch to, from the AME2012 mass table
up to a device-callable `deex::deexcite()`. The defaults are not assumed: they are dumped from
the install into `ref/oracle/deex_params.csv` and every dispatch decision below is made from
one of them. `V` and not `T` throughout because no inelastic model hands this module a fragment
during transport yet - the entry point exists, its caller does not.

| Geant4 class | | Where |
|---|:--:|---|
| G4DeexPrecoParameters (`SetDefaults`) | **V** | `deexcitation/deex_params.cuh`; 32 values compared exactly |
| G4Fragment | **V** | `deexcitation/fragment.cuh` |
| G4NucleiProperties, G4NucleiPropertiesTableAME12, G4NucleiPropertiesTheoreticalTable | **V** | `data/nuclei_mass_ame12.hh` since P24 (one copy for the cross sections, the transport and de-excitation; `deexcitation/nuclear_masses.cuh` re-exports it), `data/ame12_masses.hh` (3,353), `data/nuclei_theoretical.hh` (8,979); 18,407 (Z, A), all four dispatch branches, worst 0; and P24's `nuclei_mass_levels.csv`, 49,225 (Z, A) to A = 400, level, mass and binding energy exact (docs/RISK.md V238) |
| G4PairingCorrection, G4ShellCorrection, G4CameronGilbertPairingCorrections, G4CameronGilbertShellCorrections, G4CookPairingCorrections, G4CookShellCorrections, G4CameronTruranHilfPairingCorrections | **V** | `deexcitation/corrections.cuh`, `data/shell_pairing.hh`; 18,407 (Z, A), worst 0 |
| G4CameronTruranHilfShellCorrections, G4CameronShellPlusPairingCorrections | **V** | same files. Their tables are private statics behind a header-inline accessor this Windows Geant4 does not export, so neither can be dumped directly; the shell-plus-pairing table is checked through `G4FissionBarrier`, its only default consumer, over 4,963 (Z, A) at worst 2.1e-14 |
| G4EvaporationLevelDensityParameter, G4NuclearLevelData::GetLevelDensity | **V** | `deexcitation/corrections.cuh` |
| G4NuclearRadii, G4VCoulombBarrier, G4CoulombBarrier + its six ejectile subclasses, G4FermiCoulombBarrier, G4GEMCoulombBarrier | **V** | `deexcitation/coulomb_barrier.cuh`; 612 points, worst 4.0e-15 |
| G4NuclearLevelData, G4LevelReader, G4LevelManager, G4NucLevel | **V** | `data/level_data.cuh`, `data/level_index.hh`; the whole PhotonEvaporation5.7 dataset - 3,110 files, 3,108 managers, 174,411 levels, 268,190 transitions - reproduced bit for bit |
| G4KalbachCrossSection, G4ChatterjeeCrossSection, G4VEmissionProbability, G4EvaporationProbability + its six subclasses, G4EvaporationChannel | **V** | `deexcitation/evaporation.cuh`; 2,600 points, worst 4.4e-16 |
| G4GEMChannel, G4GEMProbability and the 60 `G4<Xx>GEMChannel` / `G4<Xx>GEMProbability` pairs | **V** | `deexcitation/gem.cuh`, `data/gem_levels.hh` (60 channels, 1,617 excited states); 4,320 probabilities, worst 0 |
| G4CompetitiveFission, G4FissionBarrier, G4FissionProbability, G4FissionParameters, G4FissionLevelDensityParameter | **V** | `deexcitation/fission.cuh`; 20,000-odd points, worst 2.1e-14. `EmittedFragment`'s exception after 100 failed splits is refused by name on the output, because a kernel cannot throw. **`FissionCharge` (.cc:292) and `FissionKineticEnergy` (.cc:363) call `G4RandGauss::shoot(mean, sd)`, which is `CLHEP::RandGaussQ`, through `core/rand_gauss_q.cuh` since P17** - one uniform per value, no pair and no state - where the port carried `CLHEP::RandGauss`'s polar method with a `GaussCache` threaded through both; the cache and its parameter are gone, and the count is asserted off a tape in `tests/test_rand_gauss_q.cu` (docs/RISK.md V185) |
| G4PhotonEvaporation, G4GammaTransition | **V** | `deexcitation/photon_evaporation.cuh`; 112 probabilities, worst 5.2e-16 |
| G4FermiBreakUpVI, G4FermiFragmentsPoolVI, G4FermiFragment, G4FermiPair, G4FermiChannels, G4FermiDecayProbability | **V** | `deexcitation/fermi_breakup.cuh`; pool of 991 fragments, 450 pairs and 4,679 channels, 2,802 predicate rows and every cumulative probability at worst 0 |
| G4UnstableFragmentBreakUp | **V** | `deexcitation/excitation_handler.cuh` |
| G4Evaporation, G4EvaporationDefaultGEMFactory (the 68-channel order) | **V** | `deexcitation/excitation_handler.cuh` |
| G4NistManager::GetIsotopeAbundance, as the predicate the handler and G4Evaporation use it as | **V** | `data/natural_isotopes.hh`; 311 (Z, A) of 2,908 tabulated |
| **G4ExcitationHandler** | **P** | `deexcitation/excitation_handler.cuh`, entry point `deex::deexcite()`. Statistically validated on 17 campaigns x 20,000 events, 2.48M products, worst 4.1 sigma. **Refused by name:** the hyper-nucleus path (`nL != 0`), and the PDG code of an excited heavy ion - `G4IonTable::GetIon` snaps E* to G4ENSDFSTATE and puts a *run-dependent* isomer index in the code's last digit, so the module emits (Z, A, E*, floating level) and a PDG code only for the eight species with a fixed definition |
| G4StatMF and its nine helpers | **-** | unreachable: `fMinExPerNucleounForMF` is 200 GeV per nucleon. The handler's condition is reproduced and refuses by name, so raising the parameter is reported rather than silently evaporated |
| G4NuclearPolarization, G4PolarizationTransition | **-** | `fCorrelatedGamma` is false by default; refused by name in `photon_evaporation.cuh` |
| G4FermiPhaseSpaceDecay | **-** | not a gap: `G4FermiBreakUpVI` is a cascade of two-body decays and never constructs it. Only `G4BinaryCascade` does |

Tests: `test_deex_nuclear.cu`, `test_deex_levels.cu`, `test_deex_probs.cu`,
`test_deex_models.cu` (all exact) and `test_deex_breakup.cu` (statistical).

#### 2.1.4 pre_equilibrium/exciton_model - the exciton stage and the cascade hand-over (P6)

`G4PreCompoundModel::DeExcite` and everything under it, plus `G4GeneratorPrecompoundInterface`,
the class every cascade and string model in QBBC hands its residual to. The entry point is
`preco::deexcite(fragment, excitons, ...)`, and it writes **one** product list: the
pre-equilibrium ejectiles first, then P3's whole equilibrium cascade, with
`PrecoStatus::n_preco_products` marking the boundary - so a caller sees a single list and does
not have to know where the stages met. `V` and not `T` throughout because the callers do not
exist yet: P9 (binary cascade), P10 (Bertini) and P11 (FTFP) are what reach this, and the plain
data types they fill in - `CascadeTrack`, `HitNucleon`, `WoundedNucleus` - are defined here
because this is the file that reads them.

**Why the exact half is exact.** Geant4 lets a random engine be installed, so
`ref/dump/dump_precompound.cc` drives every sampler in the package under an eight-value uniform
cycle. `SampleKineticEnergy`, `ChooseFragment`, `PerformTransition` and `PerformEmission` become
deterministic functions of (inputs, phase), and each row compares kinetic energies,
four-momenta and exciton counts **and the number of deviates the call consumed** - the part a
transcription can get wrong while still producing a plausible answer.

| Geant4 class | | Where |
|---|:--:|---|
| **G4PreCompoundModel** (`DeExcite`, `PerformEquilibriumEmission`, `ApplyYourself`) | **V** | `precompound/precompound_model.cuh`, entry point `preco::deexcite()`. 640 equilibrium exciton numbers, 1,424 gate verdicts including the four tokens the entry gate and the loop gate differ in; 15 campaigns x 20,000 events, 2.35M products, worst 3.8 sigma. `ApplyYourself` has no exact oracle and cannot have one - the initial fragment is a local - so it is checked through its consequences over 6 cases x 20,000 events, worst 2.7 sigma. The 1000-iteration guard is a JustWarning in Geant4, so it is REPORTED and the products are still produced |
| G4VPreCompoundFragment (+ `.icc`), G4PreCompoundFragment, G4PreCompoundNucleon, G4PreCompoundIon, G4PreCompoundNeutron / Proton / Deuteron / Triton / He3 / Alpha | **V** | `precompound_fragment.cuh`; 19,200 emission-probability integrals over all five `OPTxs`, 33,280 `Initialize` outputs, 8,456 sampled kinetic energies with their draw counts - all at worst 0. `SetOPTxs` is public and unlocked, which is what makes `GetAlpha`, `GetBeta` and all five inverse cross sections measured rather than transcribed-and-hoped |
| G4PreCompoundEmission (`rho`, `AngularDistribution`, `PerformEmission`), G4PreCompoundFragmentVector, G4PreCompoundEmissionFactory, G4VPreCompoundEmissionFactory | **V** | `precompound_emission.cuh`; 5,120 channel choices, ejectile four-momenta and residual states, worst 1.2e-14. The factory's order is n, p, d, **alpha, t, He3** - not the evaporation module's - and `ChooseFragment` walks it, so it is observable and is checked |
| G4VPreCompoundTransitions, G4PreCompoundTransitions | **V** | `precompound_transitions.cuh`; all four (`fUseCEM`, `fNeverGoBack`) combinations, 102,400 rates and 76,800 post-transition exciton configurations with both draw counts, worst 0 |
| G4GNASHTransitions | **V** | same file - and it is a **dead branch**. It never assigns `TransitionProb1/2/3`, the model reads all three back as the 0.0 the base constructor left, and its first equilibrium test is then `0 <= 0`: setting `fUseGNASH` switches pre-equilibrium emission off entirely. Measured on 5,120 oracle rows, transcribed as written, and reported by name rather than silently producing pure equilibrium emission. docs/RISK.md V49 |
| G4GeneratorPrecompoundInterface (`Propagate`, `PropagateNuclNucl`, `MakeCoalescence`) | **P** | `generator_interface.cuh`; four wounded nuclei x 8 phases, exact on which tracks escaped, on their summed four-momentum and on the FTF/QGS branch verdict. **Refused by name:** `G4DecayKineticTracks`, the anti-nucleus and hypernucleus arms of `PropagateNuclNucl`, and `Propagate`'s silent drop of a residual with Z > A, which is reported instead. Its QGS arm dereferences a null `GetPrimaryProjectile()` for any bare wounded nucleus - docs/RISK.md V50 *(P23c: the anti-nucleus arm of `PropagateNuclNucl` is written - no-draw escape of non-(anti)nucleons, target-only capture of p/n, projectile-only capture of pbar/nbar, Geant4's `G4int(-0.9)` = 0 charge for a captured anti-proton, the residual re-typed to its antiparticle; an anti-residual outside the six is refused by name, `anti_residual_unbound`, 443 of 18,000 census calls (anti-He3 on hydrogen 19-36% of its rows). docs/RISK.md V253)* |
| G4HETCEmissionFactory and the ten `G4HETC*` classes | **-** | refused by name in `precompound_emission.cuh`. `fUseHETC` is false and `G4DeexPrecoParameters`' setters return early outside `G4State_PreInit`, so no run reaches them and there is no oracle a transcription could be checked against - P3's Weisskopf-width case |
| G4LowEIonFragmentation | **-** | not a gap: named in five places in the whole 11.1.1 tree - its own two files, its package's CMake, the History file and `G4PhysicsModelCatalog`'s name list - and constructed nowhere, so QBBC cannot reach it |
| `useSICB` (G4VPreCompoundFragment, G4PreCompoundEmission::UseSICB, G4PreCompoundFragmentVector::UseSICB) and `DeltaR` (G4GeneratorPrecompoundInterface) | **-** | nothing to port: both are written, plumbed and never read. The barrier `useSICB` gated is now the unconditional `elim = theCoulombBarrier*0.5` in `Initialize`, so every charged channel's integral starts at HALF the barrier whatever the flag says. docs/RISK.md V49 |

Tests: `test_precompound.cu` - 374,345 exact comparisons at worst 1.2e-14, plus 21 statistical
campaigns of 20,000 events.
#### 2.1.5 Neutron radiative capture (P7), and the first wiring (P8)

`nCapture` end to end - `G4NeutronCaptureProcess` through P5's framework, on P2's
`G4NeutronCaptureXS`, with `G4NeutronRadCapture` as its one model and P3's photon evaporation
as that model's cascade. Plus the wiring layer P8 adds around it: the stage switch, the
per-process refusal ledger, and `G4Decay` in the steppers.

| Geant4 class / function | QBBC | | Where |
|---|:--:|:--:|---|
| G4NeutronRadCapture::ApplyYourself, both branches (A <= 1 two-body, A >= 5 compound) | y | **V** | `hadronic/capture/neutron_rad_capture.cuh` |
| `lowestEnergyLimit` (the A <= 1 branch's "emit nothing and still kill the neutron") and `minExcitation` | y | **V** | same. H3 + n is the case in the oracle grid where it fires: Q = -1.60 MeV, so the capture is unbound and emits nothing |
| G4DynamicParticle's four-momentum constructor / `Set4Momentum` (the `EnergyMRA2` shell test) | y | **V** | same. The comparison is on mass SQUARED with an allowance of 1e-10 MeV^2, and one ulp of a deuteron's mass squared is 7.8e-10 - so the middle branch always runs for a nucleus and a residual's kinetic energy is `t - sqrt(t^2-|p|^2)`, never `t - M(Z,A)`. Writing it the other way is 4.15e-10 out, measured |
| G4NeutronCaptureProcess (the composition: `fHadNoIntegral`, the evaluated cross section, SampleZandA, one model, CheckResult, FillResult) | y | **V** | `hadronic/capture/capture_process.cuh` |
| G4NucleiProperties::GetNuclearMass, as the capture mass balance uses it | y | **V** | `deexcitation/nuclear_masses.cuh`; 75 numbers over 15 targets and their compounds, worst 0 |
| G4PhotonEvaporation::BreakUpChain as the capture cascade | y | **V** | `deexcitation/photon_evaporation.cuh`, reused unchanged except for the two fixes below |
| **G4Decay in the transport** - in flight as a discrete competitor, at rest on the dying branch | y | **T** | `physics/stepper.cuh` (`step_hadron`, `step_neutral`) through `hadronic/wiring.cuh`. See section 3 for the channel-by-channel table, now `T` |
| `theNumberOfInteractionLengthLeft` (`G4VDiscreteProcess`'s carried count) | y | **-** | Not carried, and not an approximation: over one step lambda is a constant (Geant4 evaluates it at the pre-step energy too), so `-log(u)*lambda` re-drawn per step and `n*lambda` decremented per step are the SAME distribution - the exponential is memoryless. `decay_in_flight_length`'s header has the argument and docs/RISK.md V22 has the reason (a wider `TrackState` is what the register budget cannot afford). Every EM discrete process in this stepper already works this way. *(P22: the argument holds for a process that charges a step at the lambda it was TAKEN with - `G4Decay`, `G4HadronicProcess` - and `G4NeutronGeneralProcess` does not: it refreshes for the next material first (docs/RISK.md V219). So that ONE count is carried, on the neutron's track (`TrackState::ngp_left`), and section 2.1.8 has the row.)* |
| G4HadronStoppingProcess::AtRestGetPhysicalInteractionLength as a COMPETITOR | y | **P** | `hadronic/wiring.cuh`. It returns 0.0, which is a pre-emption and not a race: no `-log(u)*tau` beats zero, so a stopped pi-, K-, mu- or pbar is captured in Geant4 and never decayed. The port refuses it by name (`HadronicRefusal::kStopped*`) with the rest mass it costs - 139.6 MeV for a pi-, 1876 for a pbar - and in `kStage1`, where Geant4's own three at-rest captures are inactivated, both sides decay instead |

**What is refused, by name.**

- **The isomer index of an excited residual.** Geant4 ends a capture with
  `G4IonTable::GetIon(Z, A, eexc, noFloat, 0)`, which snaps E* onto G4ENSDFSTATE and writes a
  run-dependent isomer digit into the PDG code's last place (1000260572 for Fe57 at 136 keV).
  P3 refuses that digit and this module does too; 101 of the 600 deterministic oracle points
  have a non-zero one, so it is not a corner. The MASS is a separate question and was measured
  rather than refused - all 568 residuals agree with Geant4's snapped mass to the last bit - so
  `CaptureRefusal::kIsomerIonMass` reads "this row went through the snapping", not "this number
  is wrong". docs/RISK.md V40 is why it had to be asked.
- **A stale `fIndex` across captures.** `G4NeutronRadCapture` owns one `G4PhotonEvaporation` for
  the life of the run, and `G4LevelManager::NearestLevelIndex(energy, index)` short-circuits when
  the hinted level is within 10 eV of the energy asked for - so the answer can depend on the
  previous capture. It agrees with a fresh state whenever the predecessor's cascade reached the
  ground state (`GenerateGamma` leaves `fIndex = 0` there); only an isomer-terminated cascade
  leaves it elsewhere. `neutron_rad_capture_apply` takes the state as an optional argument, the
  deterministic oracle uses a fresh model per call and the statistical one uses a single model
  for 20,000 calls as a run does, and the 3.49 sigma the second passes at is the bound on the
  difference.
- **Everything P3 refuses inside photon evaporation**, unchanged: the correlated-gamma angular
  correlation, the hyper-nucleus path, and the PDG code of an excited heavy ion.
- **A cascade longer than the final state can hold** (`kSecondaryOverflow`), and an unphysical
  target (`kUnphysicalTarget`). The first fires neither on the 280,000-event campaign nor at the top of
  QBBC's window (12 GeV pions, 6 GeV nucleons on Pb207); since P24 `kMaxOutgoingParticles` is 184,
  read off both sides' largest event (Geant4 136, the port 145), where it was 512 (docs/RISK.md V237).

**Two ulps that only a recoil could see, fixed here.** `deexcitation/fragment.cuh`'s
`LorentzVector::boost_vector` divided by the energy; `HepLorentzVector::boostVector()` is
`pp * (1./ee)` (LorentzVector.cc:189), which is docs/RISK.md V37's finding for the elastic
models arriving a second time. And P3's `generate_gamma` discarded the sampled level lifetime.
Neither was visible to P3's own five tests, whose fragments are at rest - the boost vector is
then zero and the arithmetic never runs. Putting the division back moves 5493 direction
components from exactly 0 to 1.4e-13 and the kinetic energies to 2.0e-16; discarding the
lifetime again makes every secondary time wrong by 100%.

**The numbers.** `ref/oracle/capture_masses.csv` 75 masses, worst 0. `capture_det.csv`
`ApplyYourself` under a prescribed eight-value uniform cycle, so the model is a deterministic
function of (target, energy, phase): 600 calls, 1831 secondaries, and secondary count, uniforms
consumed, primary energy change, both secondary masses, kinetic energy, direction and time all
worst **0**. `capture_stat.csv` 20,000 captures per (target, energy) at a fixed seed: 1162
comparisons of moments and histogram bins, worst **3.49 sigma** against a stated limit of 5.
Tests: `test_capture.cu`, `test_wiring.cu`.

**The stage-1 like-for-like.** Geant4 QBBC B1 with every `*Inelastic`, the three at-rest
captures, `muonNuclear`, `hBrems`/`hPairProd`/`muBrems`/`muPairProd`, `CoulombScat` and
`NeutronGeneralProc` inactivated - `Decay` and `hadElastic` left active - against the port in
`HadronicStage::kStage1`, 500,000 events per run per side, nine species, 27 runs. Macros,
script, the full table and the Geant4 process dump of the stage are in `ref/b1hadron/`
(`stage1_README.md`). Against the column that is the true like-for-like for a port with decay
and no elastic scattering:

| | proton | alpha | mu+ | pi+ | K+ | mu- | pi- | K- | neutron |
|---|---|---|---|---|---|---|---|---|---|
| diff | -0.29% | -0.08% | -0.24% | -0.25% | +0.30% | +3.72% | +4.86% | +9.83% | 0 vs 0 |
| sigma | 1.9 | 0.5 | 1.6 | 1.7 | 1.9 | 24.3 | 31.7 | 58.3 | - |

The five positive-or-neutral species agree at 0.5 to 1.9 sigma with `Decay` active on both
sides, which is what P8 was for. The three negatives carry docs/RISK.md **V44** - a range-table
interpolation rule that differs for the negative of each charge pair, in this port's EM code,
found and fixed by P14 on its own branch - and not a decay defect: the port's own pi+/pi- pair
agrees with itself to 0.2% and Geant4's differs by 5%. **mu+ is the one row with nothing
missing**: `G4HadronElasticPhysics::ConstructProcess` registers an elastic process for no
lepton, so the two Geant4 columns for mu+ are bit-identical and its 1.6 sigma is a complete
comparison. What `hadElastic` is worth, from the difference between the two Geant4 columns, is
-2.42% for the proton, -4.08% for pi+, -2.16% for pi-, -0.22% for alpha, +0.22% for K+ and
+0.72% for K-.

**What P8 wired, and what it did not.** `G4Decay` is reached, for every species Geant4 gives
one and P4 has a table for, in flight and at rest. `hadElastic` and the neutron general
process are NOT reached, and the reason in both cases is data that is not on the device rather
than a model that is not written:

- **hadElastic** needs `SampleZandA` to pick an isotope, and no table in this port holds
  isotope ABUNDANCES - `data/natural_isotopes.hh` is deliberately the set and not the weights,
  `data/isotope_list.hh` is amin/amax/aeff, and `data::Material` has no isotope field to
  upload one into. The recoil is (Z, A)-resolved (G4ChipsElasticModel's tables are
  per-isotope), so there is no version that draws an element and stops. Its size per species is
  the difference between the two Geant4 columns of `ref/b1hadron/stage1_compare.ps1`.
- **The neutron general process** needs P2's five tables uploaded per material, and its capture
  sub-process needs P3's PhotonEvaporation5.7 level data on the device - 174,411 levels and
  268,190 transitions, with no upload path today. `TransportEngine::Upload` refuses a
  cross-section table that arrives without its final states, so the state is enforced and not
  merely current.
  *(P8b: the level data has an upload path and a device test now - section 2.1.6 - so what is
  left of this item is P2's five combined tables and the sub-process branch in `step_neutral`.
  The refusal in `Upload` still stands and is still the thing that keeps them from arriving
  separately.)*
  *(P8d: CLOSED. `host/neutron_upload.cuh` puts the five combined tables and the two
  per-process data sets on the device - 7.43 MB for a five-material scene - the level data is
  uploaded unconditionally now, and `step_neutral` selects and applies. Section 2.1.8.)*

#### 2.1.6 The isotope abundances, hadElastic and CoulombScat in the steppers (P8b)

The two things P8 named as blocking `hadElastic` were the isotope abundances and, for the
neutron only, P3's level data. The first is closed and the process it blocked is wired for every
charged hadron Geant4 gives one to; the second is not, and the neutron's own section below says
what is left.

| Geant4 class / function | QBBC | | Where |
|---|:--:|:--:|---|
| `G4NistElementBuilder`'s isotope table - `relAbundance`, `nIsotopes`, `nFirstIsotope`, `idxIsotopes`, and the two normalisations `AddElement` and `G4Element::AddIsotope` apply | y | **V** | `data/isotope_abundance.hh`, generated by `tools/extract_isotope_abundance.pl`. 2908 tabulated isotopes over 107 elements, 311 with abundance > 0. Compared bit for bit against a QBBC-initialised `G4NistManager` for all 104 buildable elements: worst **0** on `GetRelativeAbundanceVector` and **0** on `GetIsotopeAbundance` |
| `G4EmUtility::SampleRandomIsotope` / `G4VEmModel::SelectIsotopeNumber` | y | **V** | same file, `nist_sample_isotope_n`. The subtractive loop as written, and no uniform for a single-isotope element |
| `G4VCrossSectionDataSet::SelectIsotope` (the base, abundance-weighted) through `G4CrossSectionDataStore::SampleZandA` | y | **V** | `hadronic/xs/sample_za.cuh`, now with `store_sample_za_rng` so the DRAW COUNT is Geant4's: no element uniform for a one-element material, no isotope uniform for a one-isotope element |
| `G4HadronElasticProcess` in the transport, for p, pi+-, K+-, d, t, He3, alpha | y | **T** | `physics/stepper.cuh` (`step_hadron`) through `hadronic/elastic_wiring.cuh`. The (cross section, model) pair per species is `had::elastic_channel`, transcribed from `G4HadronElasticPhysics::ConstructProcess` |
| `G4CoulombScattering` in the transport, for e+- above 100 MeV and every singly-charged hadron | y | **T** | `physics/stepper.cuh` (`step_lepton`, `step_hadron`) through `em::coulomb_fire`. P14's model, unchanged |
| `G4VEmProcess`'s integral-approach rejection for `CoulombScat` (`fEmIncreasing`) | y | **V** | `coulomb_apply`. Since P52 a muon, a hadron and its antiparticle read the process's lambda table and carry the kept energy (`em/hadron_lambda.cuh`, V1041); e+- read theirs since V1061 (`em/lepton_lambda.cuh`), so what follows is true of an e+- above 100 MeV only. The rejection is there and consumes its uniform; Geant4's CACHING of `preStepLambda` across steps (`ComputeIntegralLambda`'s 20%-of-energy window) is not, because this transport re-draws every interaction length every step. Both give the same net rate |
| `G4HadronicProcess`'s integral rejection for `hadElastic` (`fHadTwoPeaks` for p and pi+-, `fHadOnePeak` for K+) | y | **V** | `had::elastic_apply`, through P5's `integral_xs_rejects`. 27 of 132 direct calls rejected in `tests/test_step_hadron.cu` |
| `G4ElasticHadrNucleusHE`'s `G4ElasticData` tables, built and uploaded | y | **V** | `host/hadronic_upload.cuh`. Per (pion, Z) for the Z the scene contains - 18 tables and 0.35 MB for B1's elements - because the model reads one only for Z > 1 |
| `G4BGGNucleonElasticXS` / `G4BGGPionElasticXS` `BuildPhysicsTable` output, uploaded | y | **V** | same file, 3352 B and 4600 B |
| `G4AntiNuclElastic` + `G4ComponentAntiNuclNuclearXS` (pbar, nbar, the four light anti-ions) | y | **V** | P23c: `elastic/anti_nucl_elastic.cuh`, wired as `ElasticChannel::kAntiNucleus` with `G4HadronElastic` below 100.1 MeV per nucleon and the energy-range manager's draw in the overlap. SampleInvariantT's members and 9,408 samples under a shared LCG worst 2.7e-13, 0 draw-count mismatches; 8 x 20,000 whole ApplyYourself calls bin for bin; per-volume hadElastic 2,664 points worst 4.5e-16 (docs/RISK.md V252) |
| `G4NuclNuclDiffuseElastic` + `G4ComponentGGNuclNuclXsc` as `ionElastic` (`G4IonElasticPhysics`, GenericIon - every real nuclide; not d, t, He3, alpha) | y | **V** | P25: `had::ElasticChannel::kIonDiffuse` in `hadronic/elastic_wiring.cuh` - the projectile `xs::generic_ion(Z, A)` from the track's nuclide, threaded through the cross section, the target draw and `elastic_apply`; GenericIon's own integral flag (fHadIncreasing); `step_hadron` passes `h.z`/`h.a`. Against Geant4 (`tests/test_ion_elastic.cu`, `ref/dump/dump_ion_elastic.cc`): the component on 18 real nuclides x B1's elements 12,780 points at 0.0; per volume against `G4HadronicProcessStore` 5,112 points, worst 4.8e-16; the REAL `G4HadronElasticProcess::PostStepDoIt` on a G4Track replayed under one LCG, 2,728 calls (143 integral rejections, 48 recoils above the 70 keV cut - 25 protons, 23 C/N/O GenericIons), 0 draw-count mismatches and every output at 0.0; 6 x 20,000 calls bin for bin. Host against device on 36 ion cases and a C12 beam (`tests/test_step_hadron.cu`). It was **-** (`kIonDiffuseNotWired`) from P8c to P25, with a bound of ~1e-9 per recoil that was wrong: the mean free path is 6-30 cm in water, tissue and bone, not metres (docs/RISK.md V267-V270). See section 2.1.7 |
| `G4NuclearLevelData::UploadNuclearLevelData` - PhotonEvaporation5.7 on the device | y | **V** | `host/level_upload.cuh`. 3108 managers, 174,411 levels and 268,190 transitions, **9.52 MB**. Every manager's level count, level energies, lifetimes, spins and transitions are read through the cascade's own accessors on the host and on the device and compared **exactly**: 0 disagreements. The cascade on top of it - `G4NeutronRadCapture::ApplyYourself` through `G4PhotonEvaporation::BreakUpChain` - runs 448 captures over 14 targets and 4 energies on both sides: 1783 secondaries, worst **5.82e-11 MeV** absolute on an energy and **2.23e-11** on a direction component. `tests/test_capture_device.cu` |
| the same, at initialisation, whether a neutron arrives or not | y | **T** | `TransportEngine::SetNuclearLevelData` was OFF by default, which Geant4's `G4ExcitationHandler::SetParameters` is not, because the one consumer - the capture sub-process of `G4NeutronGeneralProcess` - was not wired and `read_all_level_data` opens 3110 files against a B1 run whose whole transport is 750 ms. *(P8d: ON by default now, which is what this row said would happen "the day the neutron is wired". The setter survives for a gamma- or electron-only run that cannot make a neutron, and `Upload` refuses the combination of a neutron cross section with no level scheme - measured, that is not a missing gamma but three times as many, docs/RISK.md V60.)* |

**What was found on the way, and all three are in docs/RISK.md.**

- **V54**: `G4NistManager::FindOrBuildElement(105)` aborts the process. The NIST table carries
  107 elements and gives every trans-uranic a fabricated 100% abundance on one isotope, so
  `BuildElement` really does build a `G4Element` for it - and `G4Element::AddIsotope` then indexes
  `G4AtomicShells`' `[105]` tables. 104 is the highest Z at which a material can exist in 11.1.1.
- **V55**: inlining the elastic package into `run_step_hadron` killed ptxas with an access
  violation. Four functions are `__noinline__` now, which is also the right answer for the hot
  path: the elastic branch fires 16 times in 900 steps and `CoulombScat`'s mean free path is
  158 m. The entry carries both the one-kernel reproducer series and the engine's own.
- **V56**: both kaons are 0.6% high in the stage-1 table, 3.4 and 3.7 sigma, and by the same
  amount for both charges - which is what rules out V44. Two candidates, neither excluded.

**The register and stack cost**, `transport_run.cu` with `-Xptxas -v`, against the same file on
main. No change in register count and +816 bytes on the hadron kernel's frame against the
16384-byte limit `Upload` sets:

| kernel | registers | stack frame | spill st/ld |
|---|---|---|---|
| `run_step_hadron` | 255 -> 255 | 3696 -> **4512** B | 68/36 -> 96/52 |
| `run_step_neutral` | 255 -> 255 | 3072 -> **3728** B | 80/36 -> 92/52 |
| `run_step_lepton` | 255 -> 255 | 2992 -> **3056** B | 56/20 -> 76/28 |
| `run_step_gamma` | 255 -> 255 | 3024 -> **2400** B | 44/20 -> 404/868 |

**The numbers.** `ref/oracle/isotopes.csv` 308 isotopes over 104 elements, worst **0** twice.
`ref/oracle/isotope_zanda.csv` 36 blocks, 135 element and 378 isotope frequencies from 200,000
`SampleZandA` draws each, worst **2.60** and **3.55 sigma** against a 5 sigma gate.
`tests/test_step_hadron.cu` runs `step_hadron` on the device and on the host for 900 steps of six
species and compares every field: worst relative deviation **3.20e-13**, with the step status,
the process that defined the step, the secondary count and every secondary's species compared
EXACTLY. The two new final states are called directly on both sides for 132 (species, energy)
cases each: `elastic_apply` worst **5.80e-11** (a recoil energy is a difference of two
target-mass-sized numbers - see the tolerance's own note), `coulomb_fire` worst **3.80e-13**.
Tests: `test_isotopes.cu`, `test_step_hadron.cu`, and `test_hadronic_process.cu` unchanged.

**The mean free paths, because they are what the counts mean.** In water:
`hadElastic` 2013 mm for a 200 MeV proton, 466 mm for a 200 MeV pi+, 836 mm for pi-, 6207 mm for
a 400 MeV K+, 829 mm for an 840 MeV alpha, and no process at all for a muon. `CoulombScat`
158 m for the proton, 434 m for the pion, 483 m for a 1 GeV muon - against B1's 300 mm envelope,
so **`G4CoulombScattering` cannot move a hadron's B1 dose however it is wired**, which is why
Geant4's stage-1 numbers barely change when it is inactivated. That is a prediction the port now
makes rather than an assumption it rests on.

#### 2.1.7 The recoil ion transported, and the depth-dose reference made like for like (P8c)

P8b wired `hadElastic` for every charged hadron, and `build_all.bat`'s proton depth-dose gate
then failed on what that produced:

```
*** 929 SECONDARIES OF SPECIES THIS PORT CANNOT TRANSPORT, 515.136 MeV ***
      GenericIon          929        515.136 MeV
  total port          599484.86 MeV of 600000 in  (99.9141%)
  FAIL: port did not deposit the beam energy - 99.9141% of it
  plateau (0-59.8 mm)  port/G4 per proton = 1.01322  (1.322%)
  FAIL: plateau dose off by 1.322%, limit 1.000%
```

Two failures and two different causes: the recoil nucleus of an elastic scatter had no kernel,
and the reference had been generated with no hadronic process at all.

**`ParticleType::kGenericIon` names two particles, and separating them is the whole of the
first fix.** `G4GenericIon` is a placeholder definition - 938.2723 MeV, charge 1 - whose
`G4ionIonisation` owns the dE/dx and range TABLES. An oxygen recoil is a different particle:
`G4IonTable::CreateIon(8, 16, 0)` builds a `G4Ions` with `GetNucleusMass(8,16)` and charge 8 and
gives it G4GenericIon's own process manager by copying its `g4particleDefinitionInstanceID`
(`G4IonTable::AddProcessManager` - it never calls `SetProcessManager`), and
`G4EmTableUtil::CheckIon` then makes `G4VEnergyLossProcess::PreparePhysicsTable` return early
for every concrete ion, so GenericIon owns the only tables that exist. So the SPECIES selects
the processes and the DEFINITION is the kinematics, and `em::SteppedHadron` is the pair.

| Geant4 class / function | QBBC | | Where |
|---|:--:|:--:|---|
| `G4IonTable::CreateIon`'s definition - mass `GetNucleusMass(Z,A)`, charge `Z*eplus`, `isIon` | y | **V** | `em::ion_particle_def` in `em/hadron_range.cuh`, on `data::nuclear_mass` - the same function the elastic recoil's own kinematics used, so a transported recoil is the particle that was emitted. Checked against `ref/oracle/ion_definitions.csv` |
| `G4IonTable::CreateIon`'s spin and magnetic moment (`FindIsotope(Z,A,0,no_Float)->GetiSpin()/2`, `->GetMagneticMoment()`, i.e. columns 6 and 7 of `$G4ENSDFSTATEDATA/ENSDFSTATE.dat` as `G4NuclideTable::GenerateNuclide` reads them) | y | **V** | P26b: `data/ensdf_ground_states.hh` (written by `tools/extract_ensdf_ground.pl`: the 2977 rows with E = 0 and flag "-", 2J and mu in J/T as written), read by `em::ion_ground_state`, `em::ion_particle_def` and `em::stepped_ion` - spin 2J/2 and `G4BetheBlochModel::SetupParameters`' `magMoment2` on CLHEP 2.4.6's `joule/tesla` and `aMag`. A per-nuclide table on the device, not a track field: `sizeof(TrackState<double>)` 264 bytes before and after. `tests/test_ion_delta.cu` sections 1-2: the table against the file (25,517 rows, 0 mismatched) and 13,320 nuclides against `G4IonTable::GetIon` (spin, `found`, mass, magMoment2 to 7.4e-16; 0 mismatched). Where ENSDFSTATE has no ground row Geant4 keeps CreateIon's J = 0, mu = 0, and so does the definition - but the delta rays of such an ion stay refused by name (next row). docs/RISK.md V260 |
| An ion's delta rays: the RATE as `G4VEnergyLossProcess::PostStepGetPhysicalInteractionLength` forms it for an `isIon` particle (GenericIon's `ionIoni` at `E*massRatio` times `ChargeSquareRatio(track)`) and the SPECTRUM from `G4BetheBlochModel`/`G4BraggIonModel::SampleSecondaries` on the ion's own definition (mass, `formfact`, spin, `magMoment2`, `massRate`), the model chosen by GenericIon's process at the scaled energy | y | **V** | P26b: `em::ion_delta_xs` and `em::sample_ion_delta` (em/hadron_delta.cuh), called by `step_hadron` for a real ion with a ground row; until P26b refused per step (`kIonDeltaRay`, V200, V248). `tests/test_ion_delta.cu` sections 3-5 against `ref/oracle/ion_delta*.csv` (`dump_ion_delta.cc`): the rate at 1,632 points, worst 1.6e-15; the sampler driven deviate for deviate by Geant4's own scripted engine, 8,160 draws - transfer, the inner rejection's threshold and the form-factor rejection's threshold EQUAL, final state 2.2e-16; a million calls at 816 points, chi2 610 for 816. **Until P52 the rate was the model at the pre-step energy, not GenericIon's lambda TABLE and not the integral approach (now both, V1041)** - this port's convention for every charged particle (row 60, V78) - and at the window's edge the table sits up to 31% from the model (reported by the test). **Refused by name:** an ion with NO ground-state row in ENSDFSTATE (`kIonDeltaRay`, per step, as before) - Geant4 samples it on CreateIon's J = 0, mu = 0 default. docs/RISK.md V260-V261 |
| `G4VEnergyLossProcess`'s `massRatio` / `chargeSqRatio` / `reduceFactor` for an ion, and `PostStepGetPhysicalInteractionLength`'s `if(isIon)` refresh of the charge from `currentModel->ChargeSquareRatio(track)` | y | **V** | `em::hadron_mass_ratio` and `em::hadron_charge_sq_ratio` on a `SteppedHadron`. `massRatio` is `m(G4GenericIon)/m(ion)` - the literal `0.9382723*GeV` and NOT `units::proton_mass_c2`, which differ by 3e-7 - and `chargeSqRatio` is `G4ionEffectiveCharge`'s effective charge times its `chargeCorrection`, squared, recomputed at the pre-step energy |
| `G4BraggIonModel` / `G4BetheBlochModel` for an ion, split at 2 MeV per nucleon | y | **V** | Not called: the table IS the split. `G4ionIonisation::InitialiseEnergyLossProcess` sets `eth = 2 MeV * m(GenericIon)/m_p` and selects the model at the SCALED energy, so the boundary in the ion's own energy is `2 MeV * m_ion/m_p`, which is what reading GenericIon's row at `E*massRatio` reproduces exactly. docs/PORTED.md 4.3's rule: Geant4 does not run the model, it runs a table built from it |
| `G4ionIonisation`'s `SetLinearLossLimit(0.02)` | y | **T** | `step_hadron`. `G4EmParameters::LinearLossLimit` is 0.01 and `G4ionIonisation`'s constructor overrides it, so the alpha, He3 and a generic ion invert the range table at twice the fractional loss a proton does. This was a flat 0.01 for all of them; it decides which of `AlongStepDoIt`'s two expressions computes a step's loss and cannot move a total |
| `G4IonFluctuations` with the ion's effective charge (`SetParticleAndCharge(part, q2)` under `if(isIon)`) | y | **T** | `step_hadron`. The ALPHA keeps the bare 4 - `G4EmTableUtil::CheckIon` excludes deuteron, triton, alpha+ and alpha by name, so `SetParticleAndCharge` is never called for it and `G4IonFluctuations::InitialiseMe` sets `effChargeSquare = charge*charge`. He3 and every real nucleus are not on that list and get the dynamic ratio; He3 was passing a bare 4 until now |
| `G4hMultipleScattering("ionmsc")` with `G4UrbanMscModel`, `fMinimal`, `facrange` 0.2, no lateral displacement | y | **T** | **No longer substituted, since P8e.** The model is general and oracled (section 1.1), the dispatch in `step_hadron` is live - `kUrbanIonMscWired` is true - and the three configuration numbers are on every row of `ref/oracle/ion_msc_step.csv`, read off the process on the particle's own manager rather than assumed. What held it off for a package was a compiler wall in `transport_run.cu` and not physics: docs/RISK.md **V63**, **V65** for the split that removed it, **V66** for what the substitution cost. P8c's own bound on that cost turned out to be the right shape and the wrong reason - a recoil's msc really does nothing, but not because it "dies on its first step": `ComputeTruePathLengthLimit` returns before the step limit when `currentRange*doverrb < presafety`, which for a range under 10 um is true anywhere but a hair from a boundary |
| `G4VEmModel::CorrectionsAlongStep` under `if(isIon)` - the `q2(E_mid)/q2(E_pre)` correction `G4VEnergyLossProcess::AlongStepDoIt` applies to He3 and every real nucleus and not to an alpha, deuteron or triton | y | **T** | P26: `em::ion_corrections_along_step` (`em/hadron_range.cuh`), applied in `step_hadron` after the mean loss and before the fluctuations, as `AlongStepDoIt` applies it. Against the running G4BraggIonModel/G4BetheBlochModel (`ref/oracle/ion_corrections.csv`, `tests/test_ion_corrections.cu`): He3, C12, O16, Fe56 in B1's four materials, 0.1-1000 MeV/u, losses 1-99% with the 5% guard on both sides - 4,080 rows, 1,944 corrected, worst 2.05e-15, the factor down to 0.605; 816 alpha rows unchanged on both sides (docs/RISK.md V247). `G4EmCalculator::GetDEDX` runs it over 1 nm, where it is inert, so `ion_tables.csv` is still the right comparison for a table |
| `G4RadioactiveDecay` for an unstable nuclide | n | **-** | Not in QBBC's chain at all (docs/HADRONIC_PLAN.md section 2), so a real nucleus never decays here and `step_hadron` says so rather than relying on G4GenericIon's placeholder PDG code being absent from every decay table |
| `TrackSpeciesIndex` entries and kernel instantiations for He3 and GenericIon | - | **T** | `core/track_buffer.cuh`, `host/transport_run_impl.cuh`. He3 was pure plumbing - its dE/dx, effective charge, fluctuation model and elastic channel were all in place and it had no index |
| the nuclide on the track | - | **T** | `TrackState::ion_za`, `z*512 + a` in an `unsigned short`. **It costs the struct nothing**: `species` is an int at offset 0 and `pos` is a `Vec3<double>` needing 8-byte alignment, so four bytes of padding already sat at offset 4. `sizeof(TrackState<double>)` is 248 before and after, asserted in `tests/test_ion_transport.cu` section 3 rather than claimed. The buffer pays two bytes a slot out of 236. In a float build `Vec3<float>` aligns to 4 and the struct would grow; that build is not the default (docs/RISK.md N2) |
| a primary GenericIon: `G4ParticleGunMessenger`'s `/gun/particle ion` + `/gun/ion Z A [Q E flb]`, `G4IonTable::GetIon(Z, A, E)`'s definition, the nuclide on the seeded track | y | **T** | P30: `g4/G4UImanager.hh` (`ApplyGunCommand`), `g4/G4ParticleGun.hh` (`G4IonTable`, `SetParticleCharge`), `Primary::ion_za` -> `seed_from_primaries` -> `seed_track_slot`. A C12 seeded as a primary is the C12 `push_nucleus` emits, to the bit, in four materials (`tests/test_ion_primary.cu`); the parser and every error path in `tests/test_ion_gun.cu`. **Refused by name:** an excited ion (E > 0), a floating level base, `/gun/ionL`, a (Z, A) of nuclear mass zero, Z >= 128 or A >= 512. Q is held on the gun and transported as the bare nucleus - exact without a field (docs/RISK.md V274). The bare `GenericIon` placeholder is refused at `/run/beamOn`. **The B1 rows are not yet Geant4's**: the interaction kernel gives every nucleus charge 1 and the drain loop abandons a track past 1,000 iterations - neither P30's file; mended in an experiment the three rows are inside 2.1 sigma (V276) |

**The second fix is the reference.** `ref/proton/proton_depth.cc` ran `G4EmStandardPhysics` and
nothing else, with a note explaining that comparing against QBBC "would measure that absence
rather than the stepper". That stopped being true when P8 and P8b wired `G4Decay`, `hadElastic`
and `CoulombScat`. It is QBBC on both sides now, with **only what the port lacks inactivated on
the Geant4 side** - the plan's own rule (section 4) - and the run prints
`/particle/process/dump` for the proton and for GenericIon so the configuration is recorded by
what ran rather than by what was intended.

What the dump reads, and it is the whole statement of the comparison:

```
G4ProcessManager: particle[proton]                G4ProcessManager: particle[GenericIon]
[0] Transportation      Active                    [0] Transportation      Active
[1] msc                 Active                    [1] msc                 Active
[2] hIoni               Active                    [2] ionIoni             Active
[3] hBrems              InActive                  [3] ionInelastic        InActive
[4] hPairProd           InActive                  [4] ionElastic          InActive
[5] CoulombScat         Active
[6] hadElastic          Active
[7] protonInelastic     InActive
```

**Two names the UI refuses, and both are V53's mechanism.** `/process/inactivate
neutronInelastic` and `/process/inactivate photonNuclear` both answer `illegal process (or
type) name`, because each is a sub-process inside a general process and is on no manager:
`G4HadProcesses::BuildNeutronInelasticAndCapture` hands the neutron's to
`G4NeutronGeneralProcess::SetInelasticProcess`, and
`G4EmExtraPhysics::ConstructGammaElectroNuclear` hands the gamma's to
`gproc->AddHadProcess(gnuc)` because `G4EmStandardPhysics::ConstructProcess` calls
`SetGeneralProcessActive(true)`. The neutron's comes off with `NeutronGeneralProc`, which is in
the list. The gamma's cannot come off at all without taking Compton, the photoelectric effect,
Rayleigh and conversion with it - processes this port HAS - so it is left on, and the arithmetic
that makes it inert is in the source: nothing in this configuration makes a photon above about
0.5 MeV, and `G4GammaNuclearXS` is a giant-resonance cross section starting near 10 MeV.

**And the phantom is 150 mm wide rather than 50.** `tools/compare_depth.ps1`'s first metric is
energy in against energy deposited, limit 1e-6, justified as "it should be exact on both sides -
the phantom is deeper than the range". Deeper is not wider: an elastic scatter off oxygen leaves
a 100 MeV proton nearly all of its energy at any angle, so one scattered near 90 degrees runs
its whole 77 mm range sideways and out of a 50 mm half-width box. Measured on the new reference,
100,000 events: **112 MeV of 10,000,000 left the phantom, 1.1e-5, eleven times the limit**. That
is energy Geant4 genuinely transported out of the box, so the phantom was widened to hold it
rather than the limit widened to excuse it - the same rule this package applied to the plateau.
At 150 mm the deposited total is 100.0000% of the beam energy on both sides.

**The numbers.** `tests/test_ion_transport.cu`, six sections:

* the scaling is EXACTLY the identity for the ten species that own a table and is not for the
  three that do not - `range_for/lookup` is 0.5722 for the deuteron, 0.4139 for the triton and
  **0.1032** for He3, whose `chargeSqRatio` is the dynamic 4.0007 at 50 MeV in water;
* a stopping track's total true path length against `range_for`: proton +0.152%, alpha +0.055%,
  deuteron +0.020%, triton -0.011%, and the energy balance closes to 0 in every case;
* `sizeof(TrackState<double>)` 248 with `ion_za` at offset 4 and `pos` at offset 8, and 308
  natural isotopes round-tripping through the 16-bit field;
* `ion_particle_def` against `ref/oracle/ion_definitions.csv` for eleven nuclides, mass bit for
  bit - and that file is also where the spin refusal is bounded: 2J is 0 for C12, O16, O18,
  Mg24, S32, Ca40, Fe56 and Pb208 and non-zero for Li7 (1.5), N14 (1) and P31 (0.5);
* a nucleus stepped to a stop in water - an O16 of 0.55 MeV has a range of **1.35 um**, dies on
  its first step and deposits everything where the scatter happened, which is where Geant4 puts
  it too;
* against `ref/oracle/ion_tables.csv` - 2684 rows, eleven nuclides in B1's four materials, 61
  energies each - **`q2_eff` worst 2.30e-15**, dE/dx worst 3.67e-2 (Ca40 in air at 121 MeV,
  which is GenericIon's own table in that band), range worst 1.97e-2.

`tests/test_step_hadron.cu` on the device against the host, unchanged at 900 steps and a worst
relative deviation of **3.197e-13**, now also comparing each secondary's NUCLIDE exactly: 16
elastic scatters produced 13 recoil tracks, **7 of them GenericIon**, drawn as (Z, A) = (8, 16)
and (1, 1) - oxygen recoils in water, which is exactly the population the gate was losing.

**THE GATE, before and after.** `proton_depth.exe 6000 100 out/port_depth.csv 0.7 0.5` against
the regenerated `ref/oracle/proton_depth.csv` (100,000 events), through
`tools/compare_depth.ps1` with its limits untouched:

| metric | before (P8b, `build_all.bat`) | after | limit |
|---|---|---|---|
| total, Geant4 | exact, but see the note above | **100.0000%** | 1e-6 |
| total, port | 99.9141% **FAIL** | **100.0000%** | 1e-6 |
| plateau, port/G4 per proton | 1.01322 (+1.322%) **FAIL** | **1.00158** (+0.158%) | 1.000% |
| R80 | G4 77.798, port 77.743, diff -0.054 mm | G4 **77.730**, port **77.742**, diff **+0.012** mm | 0.5 mm |
| 80-20 falloff width | G4 1.126, port 1.166, diff +0.040 mm | G4 **1.152**, port **1.166**, diff **+0.014** mm | 0.15 mm |

Both failures closed, and by different halves. The TOTAL is item 1: 929 GenericIon secondaries
carrying 515.136 MeV of 600,000 became tracks, and the banner
`*** 929 SECONDARIES OF SPECIES THIS PORT CANNOT TRANSPORT ***` is gone. The PLATEAU is item 2:
the reference's own plateau per proton rose by about 1.2% when `hadElastic` was switched on in
it, because a deflected proton takes a longer path through each slab and its recoils deposit
where they were made - and the same effect shortened Geant4's R80 by 0.068 mm, which is why R80
and the falloff width both improved as well without anything in the port changing them.

**AND THE SAME HARNESS NOW RUNS AN ELECTRON, which is P14d.** `ref/oracle/run.bat` has had the
line since P14c - 100,000 e- of 1 GeV into 4,000 mm of water in 20 mm slabs, 400 mm of
transverse half-width, the phantom sized for a shower rather than for a track - and the Geant4
half was produced then. The PORT half could not be quoted, because every lepton died in the
`G4_Galactic` world on its first step: docs/RISK.md V84, closed by **V96**.

| 100,000 e- of 1 GeV, 4 m of water | Geant4 11.1.1 | port | diff |
|---|--:|--:|--:|
| contained in the phantom | 97.6448% | **97.8498%** | +0.205 pp, **+0.21%** |
| entrance half, 0-2,390 mm, per electron | - | 0.99989 | **-0.011%** |
| R80, the distal 80% of the peak | 1,079.258 mm | **1,081.695 mm** | **+2.437 mm, +0.23%** |
| 80%-to-20% distal falloff | 1,152.746 mm | 1,172.994 mm | +20.248 mm, +1.76% |
| shower maximum, parabolic through three 20 mm bins | 683.6 mm = 1.90 X0 | 652.9 mm = 1.81 X0 | -30.7 mm |

The last row is the weakest number in the table and not the strongest: the curve is flat to 0.4%
over +/- 80 mm about its maximum, so a parabola through three bins at 100,000 events is fitting
noise, and bin for bin through that region the two agree to 0.2-0.6%. What is well determined is
the integral, the entrance half and R80, and they agree to about two parts in a thousand. The
port keeps slightly more of the shower, consistent with its 1.76%-longer distal tail. docs/RISK.md
V96 has the before-column - 0.0000% contained - and the five-seed gamma gate the fix was judged
on.

**The register and stack cost**, `transport_run.cu` with `-Xptxas -v`, measured on this branch
before and after. `run_step_hadron` goes from 11 instantiations to 13 - He3 and GenericIon - and
docs/RISK.md V55 is the entry about what happened the last time that translation unit grew:

| kernel | instantiations | registers | stack frame | spill st/ld | cmem[0] |
|---|---|---|---|---|---|
| `run_step_hadron` | 11 -> **13** | 255 -> 255 | 4512 -> **4576** B | 96/52 -> 100/52 | 1584 -> 1600 |
| `run_step_neutral` | 2 | 255 -> 255 | 3728 -> **3744** B | 92/52 -> 96/52 | 1608 -> 1624 |
| `run_step_lepton` | 2 | 255 -> 255 | 3056 -> **3040** B | 76/28 -> 80/28 | 1448 -> 1464 |
| `run_step_gamma` | 1 | 255 -> 255 | 2400 -> **2416** B | 404/868 -> 368/676 | 1448 -> 1464 |

+64 bytes on the hadron kernel's frame against the 16384-byte limit `Upload` sets, no change in
register count, and ptxas survived. The **+16 bytes of cmem[0] on every kernel is the `ion_za`
pointer** - two `TrackBuffer`s passed by value, eight bytes each - which is a check on the claim
that the field itself is free: the STRUCT did not grow (`sizeof(TrackState<double>)` is 248
before and after), and the only thing that did is the argument list. One of the thirteen hadron
entries spills 184/140 rather than 100/52; that is the instantiation carrying the ion branch.

Compile time is the thing to watch rather than the frame. The translation unit took about
ninety minutes on this machine for the thirteen-plus-four entry points, against the eight
minutes V55 records for eleven - with three Geant4 cmake builds running beside it, so it is not
a clean measurement, but the direction is the one V55 warns about and the next package to add a
kernel should measure it with V55's one-kernel reproducer before it adds one.

*(P8d re-measured it clean, on the same seventeen entry points and with nothing else running:
**22 minutes 13 seconds**. So the ninety was the three cmake builds and not the translation unit,
and V55's "wrong direction by an order of magnitude" is a factor of 2.8 rather than 11. Section
2.1.8 has the after figure.)*

#### 2.1.8 The neutron general process in the neutral stepper (P8d)

The last open item of Phase 2's first wiring, and the row that had been `0.0000 +/- 0.0000`
against `0.0000 +/- 0.0000` since P8.

| Geant4 class / function | QBBC | | Where |
|---|:--:|:--:|---|
| `G4NeutronGeneralProcess::PostStepGetPhysicalInteractionLength` and `CurrentCrossSection` - one interaction length off table 0 below 20 MeV and table 3 above it, with the zone test `energy <= fMiddleEnergy` | y | **T** | `step_neutral` in `physics/stepper.cuh`, through `had::NeutronGeneralXs::total` and `had::neutron_general_length` (`physics/hadronic/wiring.cuh`). One `log(ekin)` per step, handed to every lookup, as Geant4 computes one `fLogEnergy` per step and `ComputeGeneralLambda` and `GetProbability` both read it. **T AGAIN SINCE P22.** P20 made it P for the one thing it did not do: 11.1.1 calls `CurrentCrossSection` - setting `currentInteractionLength` for the material the track is in NOW - BEFORE `theNumberOfInteractionLengthLeft -= previousStepSize/currentInteractionLength`, so a step that ends on a boundary is charged at the NEXT material's mean free path, and this transport drew a fresh length every step, which is the other order (docs/RISK.md V219). The count is carried on the neutron's track now (`TrackState::ngp_left`, with `ngp_prev_step` as `previousStepSize`) and the GPIL is transcribed from `CurrentCrossSection` on: refresh first, `-G4Log(G4UniformRand())` when the count is negative (at a zero cross section too), otherwise the charge and this process's own clamp `std::max(n, 0.0)`, and the limit `n * currentInteractionLength`. `tests/test_neutron_general.cu` section 6 asserts it to the bit at a water/bone face (docs/RISK.md V231). B1 against QBBC as it ships: the 100 MeV and 1 GeV neutron beams +0.64% (+1.0 sigma) and -0.90% (-0.7 sigma), where they were -40.85% (-74.1) and -36.68% (-33.3) (docs/RISK.md V230, V232). The other order stays selectable for a run against Geant4 with the general process off - `had::NeutronGeneralOrder::kReordered`, `G4GPU_NEUTRON_GP_ORDER=reordered` |
| `theNumberOfInteractionLengthLeft = -1.0` in `StartTracking` and, "in all cases", at the top of `PostStepDoIt`; `G4SteppingManager::fPreviousStepSize` (`fStep->GetStepLength()` after every step, 0 at `SetInitialStep`) (P22) | y | **T** | `TrackState::begin` and `seed_track_slot` for a new track; `step_neutral` immediately before `select()`'s uniform, so an elastic survivor and a queued inelastic neutron both draw afresh, and NOT on the time cut's branch (which returns first in Geant4 too) or when transportation limited the step; `run_interaction` again for a primary that survives P15's queue; `ngp_prev_step` is the step's own `rep.true_length`, push included. Section 6 (a) and (d), each run once with its fix removed (V231) |
| the order as a switch - 11.1.1's, or each step charged at the mean free path it was taken with (`G4HadronicProcess`'s order, ref/b1ngp's `B1NGP_PATCH=1`) (P22) | - | **T** | `had::NeutronGeneralOrder`, beside `HadronicStage`; `TransportEngine::SetNeutronGeneralOrder` and `G4GPU_NEUTRON_GP_ORDER`. 11.1.1's was the default until V977, because it is the oracle; since then the reordered one is, with tables from 1e-5 eV, unless `G4GPU_NEUTRONS=11.1.1`. The reordered one is `step_neutral` before P22 to the bit - the same expression, the same stream: under it the two neutron beams read 133.066 and 78.435 nGy, V230's numbers to every digit. Every run on which the general process could act prints which order it ran in, and g4dose prints it on every run |
| `PostStepDoIt`'s sub-process choice - one uniform, `q <= GetProbability(1)` then `(2)` below the middle energy and `q <= GetProbability(4)` above it, with the **order swap** between the zones | y | **T** | same, through `::select`. One uniform, drawn where `G4double q = G4UniformRand()` is |
| the elastic sub-process: `G4HadronElasticProcess` with `G4NeutronElasticXS` and `G4ChipsElasticModel` | y | **T** | `hadronic/neutron_wiring.cuh`, `neutron_elastic_apply`. The neutron shares the MODEL with the proton and not the data set - `G4HadronElasticPhysics::ConstructProcess` line 147 builds `new G4HadronElasticProcess()` with a Chips model and hands it to `G4HadProcesses::BuildNeutronElastic`, which supplies `G4NeutronElasticXS` |
| `fXSType == fHadNoIntegral` for a neutral particle, and what follows from it | y | **V** | `G4HadronicProcess::BuildPhysicsTable` guards the whole integral-approach setup with `charge != 0.0`, so the neutron's elastic and capture sub-processes draw NO rejection uniform and do NOT recompute the cross section - the element is drawn from the partial sums the caller left. Both halves are in `neutron_elastic_apply`'s header |
| `fCurrentXSS->ComputeCrossSection` before delegating, **and only for a material with more than one element** | y | **T** | `step_neutral`. With one element `SampleZandA` takes element 0 and draws no uniform, so the call has no answer attached; with more, the partials are what the target draw reads |
| the capture sub-process: `G4NeutronCaptureProcess` with `G4NeutronCaptureXS` and `G4NeutronRadCapture` through `G4PhotonEvaporation::BreakUpChain` | y | **T** | `neutron_capture_apply`, over P7's `capture_final_state` and P3's cascade. The secondaries are emitted inside the `__noinline__` function so that its two 16-entry arrays never cross into the kernel's frame |
| the inelastic sub-process | n | **-** | **Refused by name**, `had::HadronicRefusal::kNeutronInelastic`, with the kinetic energy it costs. It is SELECTABLE - `BuildPhysicsTable` sums all three unconditionally, so leaving the term out of table 0 would be a different cross section - and above 1 MeV it is a large share: measured, **18.2% of interactions in water at 10 MeV, 38.6% in air, 25.5% in bone, 50.7% in lead**. The neutron is killed with its energy deposited locally, which is the conservative disposal and is NOT what Geant4 does with it |
| `HadronicStage::kStage1` - the neutron with `EnableNeutronGeneralProcess` FALSE, i.e. `hadElastic` and `nCapture` as separate processes on their own data stores with their own interaction lengths | y | **T** | `step_neutral`. A DIFFERENT COMPETITION and not the general table minus a term: docs/RISK.md V60 for the finding that made the configuration reachable at all, and `ref/b1neutron/` for the reference binary |
| the five tables and the two per-process data sets on the device | - | **T** | `host/neutron_upload.cuh`. **7.43 MB** for a five-material scene: `ParticleXsTable` copied with its `std::vector`s empty and its three pointers repointed, which is the arrangement `data/particlexs_data.cuh`'s own comment describes |
| P3's level scheme uploaded whether a neutron arrives or not | y | **T** | `SetNuclearLevelData` is ON by default now (9.52 MB), which is Geant4's answer in `G4ExcitationHandler::SetParameters` and what section 2.1.6's row said would happen "the day the neutron is wired" |

**THE NUMBERS.** `tests/test_neutron_general.cu`, five sections (six since P22), on a scene of
water, air, bone-compact and G4_Pb - lead because B1's four materials stop at Z = 20 and have no
large capture cross section:

* **the upload, exactly.** 61,230 EXACT comparisons and 9,420 tolerant ones over 4,710
  (material, energy) probes - every node and every bin midpoint of both grids for five
  materials - read through the transport's own accessors (`::total`, `::select` at nine q
  values, `neutron_sub_xs_per_volume`). **0 disagreements.** Worst deviation 1.949e-16 on the
  five combined tables and 1.896e-15 on the two per-process sums. The split is not cosmetic: at
  a NODE the value is the uploaded double and is compared exactly, between nodes the
  interpolation is a multiply-add that nvcc contracts to an FMA and MSVC does not, and the
  per-process sums accumulate `total += n_atoms[i]*sigma_i` over up to nine elements.
* **the sub-process frequencies against the partials, both configurations.** 200,000 draws of
  `step_neutral` itself per cell, 40 cells (2 stages x 4 materials x thermal/1 keV/100 keV/1
  MeV/10 MeV), in a 1e9 mm box so geometry never wins: **worst z = 2.57** against a 5-sigma
  gate. The two stages are predicted by two different formulas - the general table's cumulative
  partials in `kFinal`, `sigma_el/(sigma_el+sigma_cap)` in `kStage1` - so passing both is a
  statement that the two competitions are the two competitions.
* **`step_neutral` host against device**, 1600 tracks x three configurations, every field
  including each secondary's species, nuclide and energy: **0 disagreements.** The elastic energy
  balance closes to **2.810e-11 MeV** absolute, which is two ulps of a lead target's mass - the
  recoil energy is `lv.e() - mass2` with both terms of order 1.9e5 MeV, so the limit on that
  field is absolute and not relative.
* **the capture cascade's length against the capacity it is given.** 35,590 captures over every
  element of the four materials at five energies: **3.10 secondaries per capture** (P7's oracle
  measured 3.05 over 600 calls) and a longest cascade of **10** against a capacity of 16. The
  capacity costs 353 bytes of `run_step_neutral`'s frame per unit, so it is a number that has to
  be justified by the physics rather than chosen for comfort.
* **and what a null level scheme does**, which is the claim `Upload`'s refusal rests on: 2000
  thermal captures in lead give 26,485 secondaries carrying 14,609.9069 MeV with a null table
  against 9,021 carrying 13,694.7198 MeV with the real one. Three times the multiplicity, not
  none. docs/RISK.md V60.
* **and since P22, the order a boundary step is charged in** (section 6). One 100 MeV neutron
  from a water world into a bone slab 50 mm away, its uniforms written by the test: the second
  step is **54.151149565 mm** under 11.1.1's order (the water step charged at bone's mean free
  path, 216.605 mm) against 75.035914327 mm reordered (at water's, 371.978 mm), and **0 mm** - the
  neutron interacts on the face - when bone's charge uses the count up, against 10.830229875;
  the count is -1 after the interaction and the next step draws afresh; a track's first step
  charges nothing although its struct held another track's count; `TrackBuffer` carries the two
  fields for a neutron only; the same walk on the device against the host. Each assertion run
  once with its fix removed (docs/RISK.md V231).

**THE STAGE-1 LIKE-FOR-LIKE, AND THE ROW IS NOT A ZERO ANY MORE.** 500,000 neutrons of 100 MeV
into B1, the Geant4 side through `ref/b1neutron/` - Geant4's own example B1 with
`SetEnableNeutronGeneralProcess(false)` in a main of ours, which docs/RISK.md V60 is the entry
about - and `neutronInelastic` inactivated by name:

| | port | G4 stage 1 | diff | sigma | G4 no elastic |
|---|---|---|---|---|---|
| neutron | 54.4664 +/- 0.5408 | 54.4573 +/- 0.5361 | **+0.02%** | **0.01** | **0.0000 +/- 0.0000** |

The third column is the whole of the physics: with `hadElastic` off and `nCapture` left ACTIVE,
500,000 neutrons deposit `0 picoGy  rms = 0 picoGy`. A neutron itself has no ionisation process,
so every gray in the first column is carried by something elastic scattering made - the recoil
protons of hydrogen and the recoil nuclei of oxygen, carbon, nitrogen and calcium, which are
tracks because of 2.1.7 - and `nCapture` contributes nothing at 100 MeV on its own because
without elastic scattering the neutron never slows to where its cross section matters. So the
row tests `G4NeutronElasticXS`, `G4ChipsElasticModel` and the recoil transport, and nothing else.
`ref/b1hadron/stage1_README.md` has the process dump and what the run reports beside the dose
(7.42 MB of tables, 4453 neutrons killed past 10 us discarding 3.7e-5 MeV, and an empty refusal
ledger).

Plus, in section 3, **determinism across the launch geometry**: the same 4,800 tracks at 64 and
at 256 threads a block, tolerance ZERO, every field including each secondary's species, nuclide,
energy and direction - **0 disagreements**. `step_neutral` had no such check before, because
until P8d it emitted nothing.

**THE REGISTER AND STACK COST**, `transport_run.cu` with `-Xptxas -v`, measured on this branch
before and after. The neutral kernel's two instantiations are listed separately for the first
time, and the reason is the finding in the row below them:

| kernel | inst. | registers | stack frame | spill st/ld | cmem[0] |
|---|---|---|---|---|---|
| `run_step_hadron` | 13 | 255 -> 255 | 4576 -> **4592** B | 100/52, unchanged | 1600 -> 1616 |
| `run_step_neutral<kNeutron>` | 1 | 255 -> 255 | 3744 -> **7264** B | 96/52 -> 248/540 | 1624 -> 1640 |
| `run_step_neutral<kPiZero>` | 1 | 255 -> 255 | 3744 -> **3152** B | 96/52 -> 524/848 | 1624 -> 1640 |
| `run_step_lepton` | 2 | 255 -> 255 | 3040 B, unchanged | 80/28, unchanged | 1464, unchanged |
| `run_step_gamma` | 1 | 255 -> 255 | 2416 B, unchanged | 368/676, unchanged | 1464, unchanged |

+3520 bytes on the neutron's frame against the 16384-byte limit `Upload` sets, no change in
register count, ptxas survived, and **the PI0's frame went DOWN by 592 bytes.** That last one is
not ptxas reallocating: the species is a TEMPLATE parameter of `run_step_neutral`, so
`type == ParticleType::kNeutron` is a compile-time constant inside it and every branch this
package added folds away for the pi0 - the tables, the two cross sections, the sub-process
choice, both final states. A pi0 pays nothing for the neutron's physics, which is the property
that made one kernel for two neutral species affordable in the first place and is measured here
rather than assumed. The +16 bytes of cmem[0] on the two kernels that take a `HadronicWiring` by
value is `had::NeutronSubTables`' two pointers; the lepton and gamma kernels do not take one and
did not move.

**THE COMPILE TIME**, which docs/RISK.md V55 says is the thing to watch and which P8c could only
measure dirty. Same machine, same seventeen entry points, nothing else running, `nvcc -O2
-arch=sm_86 -Xptxas -v -c`:

| | `transport_run.cu` |
|---|---|
| main at 2a6b379 | **22 min 13 s** |
| with the neutron general process wired | **24 min 44 s** |

**+2 min 31 s, 11%**, for two sub-processes, a 2.5-decade cross-section evaluation and P3's
whole de-excitation chain arriving in the translation unit. That is what the `__noinline__` on
`neutron_sub_xs_per_volume`, `neutron_elastic_apply` and `neutron_capture_apply` bought, and it
is the number to compare the next package against. It also closes V55's own open question: P8c
recorded "about ninety minutes" for this file with three Geant4 cmake builds beside it, and the
clean figure for the same source is 22 - so the ninety was the contention, and V55's "wrong
direction by an order of magnitude" is a factor of 2.8 against the eight minutes it records for
eleven entry points.

**And the iteration was all on the reproducer**, which is V55's own advice taken: the one-kernel
translation unit of `run_step_neutral<double, kNeutron>` compiles in **75 seconds**, and it is
what found the capture capacity's 353 bytes a slot and what showed 13120 bytes at capacity 32.
The 25 minutes was paid twice - once for the baseline, once at the end - and not once per
iteration.

#### 2.1.9 One translation unit per kernel, and the two switches it freed (P8e)

Nothing in this section is new physics. It is the compiler wall that `2.1.7`'s ion transport and
section `1.1`'s Urban model had been waiting behind, and the numbers that came out once it was
gone. docs/RISK.md **V65**.

**What the engine is now.** `src/host/transport_run.cu` instantiated `TransportEngine<double,
StepTap<double>>`, and the eighteen `<<<>>>` launches inside `BeamOn` implicitly instantiated
eighteen stepping kernels into that one file: **25 min 02 s** of nvcc, and `ptxas died with
status 0xC0000005` as soon as P14b's Urban branch was live in it (V63). The kernels are declared
`extern template` under their definitions in `transport_run_impl.cuh` and defined one per
translation unit beside it - sixteen of them - which `build_engine.bat` compiles six at a time
and archives into `out/transport_run.lib`. `transport_run.cu` keeps the engine's host code and
the three utility kernels; its object went from 21 device functions to 3.

**The granularity is a measurement, and it corrects V55 and V63.** One unit per kernel FAMILY put
pi+, pi-, K+ and K- together, and ptxas died on that unit - with the Urban flag still off, on
code that compiles as four of the eighteen kernels in the single unit. Alone on an idle machine
it died in 99.7 s; one `run_step_hadron` on its own compiles in 90 s. So a translation unit does
not get safer by being made smaller, and "the translation unit is the variable" is not the whole
story: its shape is, and not monotonically in its size.

| | wall |
|---|---|
| one unit, eighteen kernels | **25 min 02 s** |
| eight family units at once (the meson unit died) | 8 min 54 s |
| seventeen units, six at a time | **6 min 31 s** |

**Registers: 255 in every stepping kernel, before and after.** The stack frames and the spill
counts move in both directions, because ptxas allocates per module - `run_step_gamma` grows 624
bytes of frame and drops from 368/676 to 52/20 bytes of spill without one character of its code
changing, which is exactly the movement V55 recorded in reverse when the unit grew. V65 has the
table. The check that none of it reaches the answer is B1's 2,000,000-event gate, which reads
**425.847 pGy +/- 0.867682 against Geant4's 427.385 +/- 0.87, 1.25138 sigma** - main's recorded
number to every digit it prints. Four more seeds: 426.195, 426.917, 427.489, 427.288 pGy.

**`kUrbanIonMscWired` is true.** Section 1.1's `V` for the ion branch becomes `T`, and the
substitution recorded since the alpha was first transported - every ion scattered by WentzelVI
because this port's Urban had only the electron's stepping half - is over. All five Urban units
compiled first time and the whole engine took 376.4 s with the flag true against 391.1 s with it
false, because Urban's stepping half is cheaper than the WentzelVI it replaces: alpha 3920 ->
3760 bytes of frame and 252/344 -> 148/208 of spill, GenericIon 4000 -> 3760 and 360/432 ->
228/296, with the proton's kernel identical in every column. Example B1's stage-1 alpha at 840
MeV over 500,000 events moves from **12,313.6 +/- 13.0** to **12,316.4 +/- 13.0 nGy** against
Geant4's **12,336.9 +/- 13.0** - from 1.27 to **1.12 sigma**, +0.023%, which is a fifth of a
sigma toward Geant4 and not resolvable. The step counts are where the model is visible: alpha
16.5 -> 16.0 steps, deuteron 14.5 -> 14.0, He3 3.5 -> 3.0, O16 1.6 -> 1.0. docs/RISK.md V66.

**The electron's `extremesmallstep` branch is on too**, which is V62's named gap and README's
open question 3. `SampleCosineTheta`'s sub-case for a step below `tsmall = min(tlimitmin,
lambdalimit)` has been in `em::urban_sample_cos_theta` since P14b generalised it; what the lepton
path lacked was the THRESHOLD, which it passed as zero and now takes from the tlimitmin the TRACK
carries - `urban_step_limit` freezes it at the first step and after each boundary, exactly as
Geant4 holds its member, and one recomputed at the sampling site would be a different number
wherever the branch fires. Decided by the gate and not by preference: five seeds of B1's
2,000,000-event run with one `constexpr` different move the dose by at most **0.0023 pGy**, and
by **-0.00036 +/- 0.00053 pGy** on the mean of the five (which shared their showers, RISK V1122),
against a per-run uncertainty of 0.87 -
so 1.25138 sigma from Geant4 becomes **1.25195**, the shipped gate reads **425.847 pGy +/-
0.86768**, and the stage-1 alpha row is **12,316.4 +/- 12.9790 nGy** to every printed digit
either way. The kernel costs nothing for it: 3024 bytes of stack frame, 84/32 spill, 255
registers and cmem[0] 1464 in both instantiations, which is V65's flag-off column to the byte.
docs/RISK.md V66.

#### 2.1.10 binary_cascade - the nucleus model, the fields, the propagator and both entry points (P9)

**P9b has started on the cascade.** The cross sections and the angular distributions its channels
sample from are in and bitwise; `Propagate`, the collision channels above them, `G4Scatterer` and
the resonance tables are not, and the two refusals below still stand. The paragraph P9 wrote is
kept as it was written, because what it says about the ion arm above 50 MeV/nucleon is still true.

**The number to read first: `G4BinaryCascade`'s cascade proper is NOT here.** Everything below is
the machinery the two binary models are built on, plus the two branches of them that reach a
compound nucleus without a cascade. What is missing is `Propagate` and the whole `im_r_matrix`
collision tree under it - `G4Scatterer`, `G4CollisionManager`, the `G4Collision*` channels, the
`G4X*` cross sections, the angular distributions and the resonance widths - and with it the ion
arm above 50 MeV/nucleon, which is where a galactic cosmic ray actually is. Section 2.2's row for
`G4HadronInelasticQBBC` still says "the cascades and the strings: none", and it is still right.

What is here is refused BY NAME at the point it would have been needed - `BicRefusal::cascade`,
`BlirRefusal::cascade`, `RkPropagation::is_refused_field_species` - and never approximated.

The nucleus model under `bic/nucleus/` is **shared with P11 (FTF)**. `nucleus_model.cuh` is the
contract header: include that one, not the four it pulls in. It states what `Init` guarantees (A
nucleons, the hard-core exclusion, zero total three-momentum) and the two things it does not -
every nucleon is off its mass shell downwards, which selects the QGS arm of
`preco::propagate_residual` (docs/RISK.md V50), and the total energy is `Nucleus3D::mass()` and
not `G4NucleiProperties::GetNuclearMass` nor `G4IonTable::GetIonMass`, three answers 11.1.1 uses
in three places.

**THE SHARED CONTRACT CHANGED ON 2026-09-19, AND P11 NEEDS TO KNOW.** Two bugs in the nucleus
model were found by the only kind of test that can see them - a replay of a recorded Geant4
stream - and fixing them moves numbers for every caller, P11's FTF included.

  * **Shape.** `Nucleus3DScratch` lost `gauss_cached` and `gauss_next`. They mirrored
    `CLHEP::RandGauss`'s thread-local statics, and `G4RandGauss` is `CLHEP::RandGaussQ`, which
    has no state at all (V180). A caller that never named those fields compiles unchanged; the
    contract's old advice that a scratch SHOULD be shared across `nucleus_init` calls is now
    simply irrelevant, because nothing is carried either way. `nucleus_model.cuh` says so.
  * **Numbers.** Every C12 built anywhere now consumes Geant4's number of uniforms and puts its
    nucleons where Geant4 puts them (V180) - no other nuclide has a Gaussian in its position
    sampler. And every nucleon of EVERY nuclide now gets a different Fermi momentum VECTOR
    (V181): the same count of draws, the same distribution, the three components reversed,
    because Geant4 builds the trial as one `G4ThreeVector(a, b, c)` and MSVC evaluates a call's
    arguments right to left.

**Is FTFP's oracle affected?** `ref/oracle/` does not move - the oracle is Geant4 and Geant4 did
not change. What moves is the PORT's answer. A P11 test that compares a distribution, a
histogram or a moment sees no difference at all, in either fix. A P11 test that replays a
recorded stream through `nucleus_init`, or that compares a single sampled nucleus nucleon by
nucleon against a dumped one, was failing before and should now pass - and if any such test was
TUNED to the old behaviour it will fail and the tuning is what is wrong. P9's own suite went
from "the ion cascade cannot be replayed at all" to twenty taped events of
`G4BinaryLightIonReaction::ApplyYourself` consuming exactly the recorded number of uniforms.

| Geant4 class | QBBC | | Where |
|---|:--:|:--:|---|
| **G4Fancy3DNucleus** (`Init`, `ChooseNucleons`, `ChoosePositions` incl. the A=12 alpha-cluster branch, `ChooseFermiMomenta`, `ReduceSum`, `CenterNucleons`, `GetNuclearRadius`, `GetOuterRadius`, `GetMass`, `CoulombBarrier`, `StartLoop`/`GetNextNucleon`, both `DoLorentzBoost`/`DoLorentzContraction` overloads, both sorts) | y | **V** | `bic/nucleus/fancy_3d_nucleus.cuh`. Radii, mass, barrier and binding energy exact on 12 nuclides; 5 replayed configurations checked for the hard core, the proton count, the per-nucleon binding energy, the off-shell invariant and the outer radius, all exact; the SAMPLING checked at 20,000 nuclei x 5 nuclides against radial and momentum histograms and five moments, worst 3.20 sigma of 400 bins and 2.15 of 25 moments. C12's cluster spread is a variance used as a sigma: docs/RISK.md V68. `ReduceSum`'s verdict is returned rather than discarded: V74. **Two stream bugs fixed 2026-09-19, neither of which any test in this suite could see** - `G4RandGauss` is `CLHEP::RandGaussQ`, not `CLHEP::RandGauss` (V180), and the three Gaussians of the C12 branch are evaluated RIGHT TO LEFT by the compiler that builds the oracle (V181). Both now have oracles of their own: `bic_gaussq.csv`, 4,027 points over all three branches of `transformQuick`, bitwise; `bic_argorder.csv`, the three uniforms and the vector Geant4 built from them |
| G4NuclearFermiDensity, G4NuclearShellModelDensity, G4VNuclearDensity | y | **V** | `bic/nucleus/nuclear_density.cuh`; 360 points of rho0, `GetRelativeDensity`, `GetDensity`, `GetDeriv` and 120 of `GetRadius` including both ends of its guard, all at 3.2e-16 against a 1e-15 bucket. The A < 17 dispatch is asserted per nuclide, not assumed. `theRsquare`'s association order is load-bearing: V67 |
| **CLHEP::RandGaussQ** (`transformQuick`, `transformSmall`, `shoot`, `shoot(mean, stdDev)`) | y | **T** | **`core/rand_gauss_q.cuh` plus the generated `core/randgaussq_table.hh` since P17 - ONE header shared by every `G4RandGauss` call on the port's path**: the C12 branch of `G4Fancy3DNucleus` below, `G4UniversalFluctuation` (two sites), `G4IonFluctuations`, `G4UrbanMscModel::Randomizetlimit`, `G4WentzelVIModel`'s displacement and `G4CompetitiveFission` (two sites), the EM ones transported, hence `T`. P9e's transcription moved there unchanged and `fancy_3d_nucleus.cuh` re-declares its names; every BIC and FTF test is byte-identical across the move. New oracle `gaussq_transform.csv` (5,735 points, every node of both tables with its neighbours, the engine-lattice tail values and the NaN arguments) and `gaussq_shoot.csv` (32,000 values of both `shoot` overloads on a recorded HepJamesRandom stream, one uniform each), all BITWISE in `tests/test_rand_gauss_q.cu`, which also asserts the draw count at every site; RandGaussQ is measured against the exact normal in docs/RISK.md V185 - variance 1.000135, worst interpolation error 1.6e-2 in z, tail bounded by the engine lattice (6.338 on Philox<double>) and not by the table. (Was `bic/nucleus/fancy_3d_nucleus.cuh` plus `bic/nucleus/randgaussq_table.hh`, 1,250 float entries, extracted by `tools/extract_randgaussq.pl` from CLHEP's `gaussQTables.cdat` with the five geometry constants read out of `RandGaussQ.cc` and asserted.) Not in the hadronic tree at all, and here because `Randomize.hh` line 47 is `#define G4RandGauss CLHEP::RandGaussQ` and `G4Fancy3DNucleus::ChoosePositions` calls it. 4,027 oracle points BITWISE, covering the series tail (`r <= 2e-6`), the fine table, the coarse table, both mirrors about 0.5 and the exact-zero return, with the branch census asserted so a thinned oracle fails instead of passing on the branches it kept. The float truncation at the end of `transformQuick` is part of the answer: removing it fails the comparison at 1.6e-7. docs/RISK.md V180 |
| G4FermiMomentum | y | **V** | `bic/nucleus/fermi_momentum.cuh`; 130 points, 3.8e-15. Not 1e-15, and the reason is `src/data/g4pow.hh`'s A13, not this file: V73. `GetMomentum`'s rejection trial is `uniform_triplet`, a named function, because THE LAST COMPONENT TAKES THE FIRST UNIFORM: Geant4 writes the trial as one `G4ThreeVector(a, b, c)` and MSVC evaluates a call's arguments right to left (V181). Reversing it changes no draw count and no distribution, so `bic_argorder.csv` is the only thing in the suite that can fail when it is wrong |
| G4Nucleon | y | **V** | `bic/nucleus/nucleon.cuh`. The two `Boost` overloads boost in OPPOSITE directions - the `G4LorentzVector` one is CERNLIB's U101 form and transforms INTO the argument's rest frame - and `G4Fancy3DNucleus::DoLorentzBoost` forwards each to the matching one |
| G4KineticTrack (the two constructors BIC uses, both momentum pairs, `GetActualMass`, the four `Update*Momentum`, `CascadeState`) | y | **P** | `bic/kinetic_track.cuh`. `theFermi3Momentum` is loaded from the nucleon and discarded two lines later, in every event: V69. The resonance-width machinery and the K0 coin flip that this row used to refuse are in `bic/im_r/decay.cuh` (P9d), two rows below |
| G4ProtonField, G4NeutronField, G4PionPlus/Minus/ZeroField, G4VNuclearField | y | **P** | `bic/nuclear_field.cuh`; 750 field points at 2.4e-14 and 750 barriers exact, on the replayed nuclei. The nucleon fields are a 0.3 fm TABLE and not a formula, and its tail returns a Fermi momentum where a field belongs; the pion fields build a nucleus mass by ADDING the binding energy. Both reproduced, both pinned by the extractor: V70. **Refused by name:** G4AntiProtonField, the three kaon and the three sigma fields - their optical coefficients are recorded as named constants and no channel this package reaches produces one |
| G4RKPropagation (`Init`, `Transport`, `FieldTransport`, `FreeTransport`, both `GetSphereIntersectionTimes`), G4KM_NucleonEqRhs, G4KM_OpticalEqRhs, and the field machinery they drive - G4ClassicalRK4, G4MagErrorStepper, G4MagInt_Driver (`AccurateAdvance`, `OneGoodStep`, `QuickAdvance`, `ComputeNewStepSize`) | y | **P** | `bic/rk_propagation.cuh`; 11 initial states x 5 nuclei x 12 steps = 7,260 position and momentum comparisons at 2.8e-13, 660 cascade states exact, and the per-step momentum transfer at 1.3e-11 MeV absolute. The exit test's short circuit is load-bearing - hoisting the intersection call out of the `||` moves the C12 neutron 2.807 relative in x. The position-error tolerance compares a time to a length and is never binding: V71. `QuickAdvance` is reached on 17 of the 55 trajectories. **Refused by name:** `G4RKFieldIntegrator`, `G4Absorber`, and the spin terms, which are dead for `nvar = 6` |
| **G4BinaryCascade::ApplyYourself**, the `theBCminP` branch | y | **P** | `bic/binary_cascade.cuh`, entry point `bic::apply_yourself()`. A nucleon below 45 MeV never enters the cascade: the whole reaction is `G4PreCompoundModel::ApplyYourself`, which is P6's. 18 cases of {p, n} on {C, O, Al, Fe, Pb} at 5-46 MeV x 5,000 events: compound (Z, A) exact, energy balance 2e-10 MeV/event, species yields worst 3.44 sigma. The 44/46 MeV pair straddles the threshold and the REFUSAL at 46 is asserted against what Geant4 did instead. **Refused by name:** the cascade proper, every pion at every energy (the species test is an `&&`), any projectile that is not a nucleon or a charged pion, and the per-secondary creator model id, which P3's product does not carry |
| **G4BinaryLightIonReaction::ApplyYourself**, the fusion arm | y | **V** | `bic/light_ion_reaction.cuh`, entry point `bic::blir_apply_yourself()`, with `SetLighterAsProjectile`, `FuseNucleiAndPrompound` and `EnergyAndMomentumCorrector`. 20 cases of {d, alpha, C12} on {C, O, Al, Fe, Pb, H} at 1-45 MeV/nucleon x 5,000 events: the fusion gate's verdict exact in all 20 including the one that returns the primary ALIVE (alpha on H at 1 MeV/nucleon - Li5 is unbound), compound (Z, A) exact in 100,000 events, energy balance 2e-10 MeV/event, species yields 3.01 sigma and kinetic energies 3.19. The rotate-to-lab block is the identity and is not carried: V75. **Refused by name:** nothing in this arm. Flipped from P to V on 2026-09-19: the P was never about this arm, it was that the model as a whole refused everything above the gate, and the row below now answers that |
| **G4BinaryLightIonReaction::Interact**, `GetProjectileExcitation`, `SortResult`, `DeExciteSpectatorNucleus` and `ApplyYourself`'s cascade arm (P9e) | y | **V** | `bic/light_ion_reaction.cuh`, `bic::blir_cascade_arm` over `bic::propagate`: the 150-try loop, both nuclei rebuilt per try on ONE shared `Nucleus3DScratch`, the impact parameter in the disc of radius `tOuter + pOuter`, one `outside` track per projectile nucleon at `(0, 0, |p|/pA, E/pA)` with `SetProjectilePotential(-Efermi)`, the split on `IsParticipant()` into spectators and cascaders, the E/p correction loop with its energy test and its momentum give-up, and the spectator fragment through P3's handler with `holes = pA - spectatorA` and zero excitons. **TWENTY ION REACTIONS REPRODUCED EXACTLY, FROM THE FIRST NUCLEON OF THE FIRST NUCLEUS TO THE LAST EVAPORATED GAMMA.** The oracle is a TAPE: `ref/dump/dump_bic.cc` wraps CLHEP's HepJamesRandom to record every value it serves across the whole public `ApplyYourself` call, with the REAL precompound model on both of its exits, and the test replays it - so the DRAW COUNT is part of the comparison and a port one uniform out of step fails on its very next number. All twenty events consume exactly the recorded number of uniforms (358 of 358, 1261 of 1261, 2114 of 2114, ... 20380 of 20380), with the status, the secondary count, every secondary's PDG and creator-model id exact, and its four-momentum at 1.4e-11 of its own total energy. Getting there cost two stream bugs that nothing else in this project could have found: docs/RISK.md **V180** (`G4RandGauss` is `CLHEP::RandGaussQ`, not `CLHEP::RandGauss`) and **V181** (the compiler that builds the oracle evaluates a call's three arguments right to left). **THE CAMPAIGN:** {d, alpha, C12} at {50, 200, 1000} MeV/nucleon on {C12, O16, Al27, Fe56}, plus **Fe56 on Al27 and on Fe56 at 200 and 1000 MeV/nucleon** - forty cases, 20,000 events each, 800,000 ion reactions - in `bic_blirapply.csv` and `bic_blirapply_status.csv`. All forty are `stopAndKill` and the verdict is exact; the compound's total charge and baryon number are exact and CONSTANT over every event of every case; species yields worst 4.02 sigma, kinetic energies 3.31, multiplicity 3.50. **The ion arm does NOT conserve energy, and the test says by how much instead of excusing it:** `EnergyAndMomentumCorrector` is a fixed-point iteration with `ErrLimit = 1e-6` and a frozen-iteration escape with no bound at all, so the event is short by `|Scale|` times the energy it started with - asserted PER EVENT, worst ratio 1.000 over 797,584 events, where one means the deficit IS the corrector's residue and nothing else. **Refused by name:** `FillVoidNucleusProducts`, 2,416 events - the destroyed-nucleus branch P9d already refuses, which on a light target at high energy is percents rather than thousandths: 5.87% of C12 on C12 at 1000 MeV/nucleon, every one of them that name. Those events are the most violent end of the distribution, so the three cases that refuse more than 1 in 100 are named, listed with their rate, and LEFT OUT of the three statistical buckets rather than compared through a hole - what is asserted about them is that every refusal carries that one name. **Since P20** the branch is answered (its own row below) and the three are compared like the rest; nine ion-on-hydrogen cases join them (forty-nine, 980,000 reactions), where the ion is the nucleus and the branch answers 11% of alphas and 66% of deuterons at 1 GeV/nucleon; and nothing in the campaign is refused by any name but a capacity - 39 of Fe56 on Fe56's 20,000 at 1 GeV/nucleon, destroyed nuclei whose products overflow the reaction's 128-entry final state (0.2%). Over the forty-nine after P20 the species yields are worst at 4.12 sigma (ic_a200_H1's surviving alpha, 2,280 against 2,025; at 200,000 events a side 22,030 against 21,865, 0.83 sigma) and the multiplicity at 3.01. P20 also found two of P9e's own: `DeExciteSpectatorNucleus` handed the spectators' sum where Geant4 hands it `momentum` (docs/RISK.md V214), and `SetLighterAsProjectile`'s frame one ulp off on every swapped event - `toBreit * (m1, 0)` evaluated as `(gamma*m1)*b` where CLHEP's product is `(gamma*b)*m1` - which, through the sign of a ground-state remnant's excitation, brought a deuteron on hydrogen out whole in 1,035 events of 200,000 against Geant4's 497, and in 513 after the fix (V216; `BlirSwapFrame` in `tests/test_bic_void.cu`, 96 components bitwise against the dump's own evaluation of the source's two statements). **Findings:** the `G4Nucleon*` `G4KineticTrack` constructor fills `theFermi3Momentum` and `Set4Momentum` zeroes it one line later, so a projectile nucleon carries no Fermi motion at all (V179); a cascade residual of ONE nucleon loses its excitation energy outright (V182); the kernel frame is 63,088 bytes against the transport's 16,384-byte limit (V183); and `EnergyAndMomentumCorrector` accepts a relative error of 1e-6 with an unbounded frozen-iteration escape - which is what the per-event bound above is made of - and ABSORBS the rest mass `GenerateGamma` creates for an internal conversion, so an ion event balances with no electron term at all where the nucleon path needs one (V184) **P24 (docs/RISK.md V235):** the final state holds `kBlirMaxSecondaries` = 168, read off Geant4's own run of the campaign (at most 134, at ic_Fe56_1000_Fe56), where 128 refused 39 of that case's 20,000 destroyed-nucleus events; `tests/test_bic_apply.cu` runs both arms through the slot's own lists and none of the 980,000 ion events overflows |
| The `im_r_matrix` collision tree: G4Scatterer, G4CollisionManager, every `G4Collision*` and `G4X*`, G4AngularDistribution and its tables, G4ResonanceNames, G4ResonanceWidth, G4PartialWidthTable, G4BaryonWidth, G4BaryonPartialWidth | y | **P** | **partly, P9b - see the rows below.** The cross sections and the angular distributions are in; the collision channels, the resonance tables, `G4Scatterer` and `G4CollisionManager` are not |
| **G4XNNTotal, G4XnpTotal, G4XNNElastic, G4XnpElastic** and every arm under them - G4XNNTotalLowE, G4XnpTotalLowE, G4XNNElasticLowE, G4XnpElasticLowE, G4XPDGTotal, G4XPDGElastic - with G4CrossSectionPatch, G4CrossSectionComposite, G4LowEXsection, G4VCrossSectionSource::FindKeyParticle and the G4PhysicsLogVector shape the four tables are poured into (P9b) | y | **V** | `bic/im_r/xsec_nn.cuh`. 6,280 points: ten sources x four nucleon pairs x 157 values of sqrt(s), including both sides of both patch boundaries at one part in 1e9. **Bitwise**, all of them. The np grid is stretched by 1% and the pp grid is not: docs/RISK.md V91. Four tables carry a zero 102nd node and one energy grid is short by one: V92. **Refused by name:** the kaon, antinucleon and gamma rows of the two PDG fits, which no channel `G4Scatterer` registers can reach; `G4XpnTotal` and `G4XpnElastic`, which nothing in 11.1.1 includes; `G4CollisionPN`, which `G4Scatterer.cc` includes and never registers |
| **G4AngularDistributionNP, G4AngularDistributionPP** and their float tables, **G4AngularDistribution** (the one-boson-exchange formula, `DifferentialCrossSection`, `Cross`, `CosTheta` in both symmetric and asymmetric forms) and `Phi` (P9b) | y | **V** | `bic/im_r/angular.cuh`, tables by `tools/extract_bic_imr.pl` into `im_r/imr_tables.hh`. **Bitwise** on 43,244 points, driven by a prescribed uniform on both sides: 31,044 of them sweep 199 values of the sample across every one of the 39 and 40 tabulated energies and the midpoints between them, so the bisection walks the whole cumulative. The narrower eight-phase set was MEASURED not to be enough - one table entry moved by 1e-5 changed none of its 1,600 angles and 75 of the sweep's. The tables are `G4float` and that is load-bearing: one float ulp in one of 7,020 entries moves a cosine by 7.5e-5. **Refused by name:** `pcm`, `dsigmax` and `sigtot`, appended to both data files and read by nothing; `NENERGYC`, a leftover of the pre-2010 22-energy shape |
| **G4CollisionNN** (`CrossSection` with its on-shell recast, the eight-component list and its order), G4GeneralNNCollision::IsInCharge, G4CollisionComposite (`CrossSection`, `IsInCharge`, the `FinalState` selection), G4VCollision::CrossSection, **G4CollisionNNElastic**, **G4CollisionnpElastic**, **G4VElasticCollision::FinalState**, and CLHEP::HepLorentzRotation (`set`, `rotateY`, `rotateZ`, `inverse`, both multiplications) (P9b) | y | **P** | `bic/im_r/collision_nn.cuh` and `im_r/lorentz_rotation.cuh`. 3,528 `IsInCharge` verdicts and 2,352 cross sections exact; 73,792 outgoing four-momentum components over 4 pairs x 2 mass shells x 3 kinematic tilts x 157 energies x 8 phases, worst 2.3e-16 with both tracks along +z, 2.5e-16 with the projectile tilted, 2.4e-15 when the target carries its own momentum - eleven ulps through the boost matrix, its inverse, two rotations and two 4x4 products. The tilt is not decoration: with everything along +z both rotations are the identity (docs/RISK.md V75) and composing with `toZ` instead of `toZ.inverse()` was MEASURED to change none of 24,576 components. **Refused by name:** `G4CollisionComposite::FinalState`'s selection over `G4CollisionNN`, because six of its eight partial cross sections are the resonance channels this package does not have - `CollisionRefusal::resonance_channels`, at the point the partial would have been needed |
| **G4Scatterer** (`GetTimeToInteraction`, `GetCrossSection`, `FindCollision`), **G4CollisionManager** (`AddCollision`, `RemoveCollision`, `RemoveTracksCollisions`, `GetNextCollision`, `ClearAndDestroy`, `Entries`) and **G4CollisionInitialState** (P9b) | y | **P** | `bic/im_r/scatterer.cuh`. 8,448 verdicts and 8,448 cross sections exact, 1,954 interaction times bitwise, over 4 pairs x 2 momentum directions x 11 energies x 24 impact parameters x 4 longitudinal separations - the impact parameters straddling all three distance thresholds (2.5231, 3.9894 and 4.7683 fm) from both sides, because five of the six exits are decided by a distance. The manager's ordering replayed over a prescribed add/remove sequence with two exact ties, compared by WHICH collision won and not by its time. The 200 mb charged cap suppresses 128 of 1,056 forward pp configurations below 15 MeV: docs/RISK.md V93, which also shows that two of the four gates provably cannot change a verdict. **The pion is in (P9d).** `FindCollision` now answers with both channels' own `IsInCharge` and `GetCrossSection` with the meson composite's buffered total, over four more pairs - pi+ p, pi- p, pi+ n and p pi+ with the tracks reversed - for 16,896 verdicts and 16,896 cross sections in all, still exact, and 2,914 interaction times. 960 of the 8,448 pion configurations collide. `Scatter` and `GetFinalState` are in the row below. **Refused by name:** a meson-baryon pair whose 32-point buffer the caller did not supply, since a device kernel cannot build one inside the call the way `G4CollisionComposite` does under `bufferMutex` |
| **The six `G4X*Table` resonance-production cross sections** (G4XNDeltaTable, G4XNDeltastarTable, G4XNNstarTable, G4XDeltaDeltaTable, G4XDeltaDeltastarTable, G4XDeltaNstarTable, through the `G4PhysicsFreeVector` each `CrossSectionTable()` builds) and **G4DetailedBalancePhaseSpaceIntegral** (P9b) | y | **V** | `bic/im_r/resonance_tables.cuh`; 50 columns x 121 and 25 x 120 extracted by `tools/extract_bic_imr.pl`. 12,100 cross sections and 9,000 phase-space integrals, **bitwise**, on every tabulated energy and the midpoint between each pair. Five of the six tables halve their cross section and `G4XNNstarTable` does not - docs/RISK.md V94, found because the port applied the half uniformly and the first `nnstar` point came back at exactly 0.5 relative. Two NNstar columns are short by eight entries and `delta(1940)` has no column at all; both pinned by the extractor. The grid's entries 1 and 2 are both 2.014 GeV, a zero-width interval, and it is unobservable because every column is still zero there. **Refused by name:** `G4XResonance::CrossSection` itself and `G4VXResonance`'s isospin, degeneracy and detailed-balance factors, which need `G4Clebsch` and the quantum numbers of thirty resonances - the TABLE half of that cross section is here and checked, the two factors are not |
| **G4Clebsch** (`TriangleCoeff`, `ClebschGordanCoeff`, `ClebschGordan`, `Weight`) and `G4Pow::logfactorial` (P9c) | y | **P** | `bic/im_r/clebsch.cuh`. 39,291 points **bitwise** - the whole (2J1, 2M1, 2J2, 2M2, 2J) box with the M values running two units past their J, so the two guards that reject them are exercised. `ClebschGordan` returns the SQUARE of the coefficient, which is the class's own convention and not a port error. The three range guards inside `ClebschGordanCoeff` are unreachable and the test asserts the count is zero; removing the M guard makes it 900. **Refused by name:** `GenerateIso3`'s sampling branch, which reads 384 uninitialised array entries, cannot select its last row or column, and returns an empty vector its only caller indexes at [0] and [1] - docs/RISK.md V106. Its three answerable early returns are kept. `Wigner3J` and `NormalizedClebschGordan`, called by nothing |
| **G4XAqmTotal, G4XAqmElastic, G4XMesonBaryonElastic**, **G4CollisionMesonBaryonElastic** (`IsInCharge` by parton count, `CrossSection`, `FinalState` with `G4AngularDistribution(false)`) and `G4CollisionMesonBaryon`'s component order (P9c) | y | **P** | `bic/im_r/xsec_meson.cuh` and `im_r/collision_meson.cuh`. 1,050 in-charge verdicts, 2,100 AQM cross sections and 900 meson-baryon elastic cross sections exact; 57,600 outgoing four-momentum components, worst 2.2e-15 with a moving target. The first pion channel in this package - and it is IDENTICALLY ZERO for a pion on a nucleon over the whole of QBBC's BIC window, because the PDG pi+p elastic fit starts at pLab = 2 GeV and a pion reaches that only at 1870 MeV of kinetic energy: docs/RISK.md V107. The only non-zero rows are a pion on a resonance. This is also the only place the one-boson-exchange formula's ASYMMETRIC branch runs. The to-resonance half and the composite's buffered total are in the row below (P9d), so nothing here is refused any more. The kaon and hyperon channels never were: they are commented out in 11.1.1 |
| **G4XResonance::CrossSection** and **G4VXResonance::IsospinCorrection** (P9c) | y | **P** | `bic/im_r/resonance_tables.cuh`. 4,950 cross sections **bitwise** through the six concrete channel families, built in the dump exactly as the six `G4CollisionNNTo*` constructors build them, and 144 isospin and IsShortLived flags checked species by species against Geant4's own definitions. The function is shorter than it looks: both entrance tracks are always nucleons, so `DetailedBalance`, `DegeneracyFactor` and `GenerateIso3` are all unreachable - docs/RISK.md V108 - and the correction reduces to `weight/pWeight`. **Refused by name:** `pWeight == 0`, which is a G4HadronicException there; the outgoing spins and masses, which nothing reads |
| **The 306 `G4Concrete*` channel instantiations**, the six `G4CollisionNNTo*` composites and the nine per-multiplet children under two of them, **G4CollisionComposite::BufferCrossSection** and **G4CrossSectionBuffer**, and `FinalState`'s selection (P9d) | y | **P** | `bic/im_r/channels.cuh`. 6,624 partial cross sections, 13,248 selections, 1,024 grid points and 768 buffer nodes, **all bitwise**, plus 613 structural checks - the count is exactly 306 and every channel balances charge. The six resonance composites have no cross-section source, so their totals come from a 32-point cache, and two of them buffer a sum of buffers: docs/RISK.md V109. **Refused by name:** the concrete channels' FINAL STATES, which need `G4VScatteringCollision::FinalState` and `SampleResonanceMass` - this file gives the selection, not what comes out of it |
| **G4VScatteringCollision::FinalState** with **SampleResonanceMass** and the `BrWig` inverse, the resonance masses and widths, and **G4VAnnihilationCollision::FinalState** (P9d) | y | **P** | `bic/im_r/resonance_fs.cuh`, masses and widths by `tools/extract_bic_imr.pl`. 29,952 outgoing four-momentum components and 14,976 draw counts and refusal flags, **all bitwise**, over twelve channels drawn from all six families x 39 energies x 8 phases, plus 555 annihilation components and 216 species properties checked against Geant4's own definitions. delta- is 117 MeV wide where its three partners are 120, and thirteen of twenty-four resonance names differ from the mass they are built with - two of them swapped: docs/RISK.md V110. Two branches of `SampleResonanceMass` are unreachable and the test asserts it. **Refused by name:** the `chargeBalance` printout; `BrWigInt1`, called by nothing; `G4XAnnihilationChannel`, so the meson-baryon to-resonance channel still cannot be SELECTED even though its final state is here |
| **G4XAnnihilationChannel** with G4BaryonWidth, G4BaryonPartialWidth and `G4Clebsch::NormalizedClebschGordan` (P9d) | y | **P** | `bic/im_r/xsec_annihilation.cuh`, two 25 x 120 width tables by `tools/extract_bic_imr.pl`. 5,390 mass-dependent widths and 2,695 cross sections, **bitwise**, over all 25 channels `G4CollisionMesonBaryonToResonance` builds x two pion charges x 77 energies. This is the only cross section a pion in the cascade has. Two of the twenty-five fall back to a CONSTANT width because their map key is missing - `N1700_Npi` clobbered by a duplicate `D1700_Npi` assignment, and no `N(2250)` key at all: docs/RISK.md V111, asserted from the oracle's own data. `hbarc` must be DERIVED as CLHEP derives it; the PDG decimal is 1.25e-7 out. **Refused by name:** the strange resonances' columns, which nothing reaches; the particle-antiparticle halving, dead for a meson-baryon pair |
| **G4BinaryCascade::FindFragments**, **DeExcite**, **DecayVoidNucleus**, **ProductsAddFinalState**, **ProductsAddPrecompound** and **G4FermiPhaseSpaceDecay** (P9d) | y | **V** | `bic/cascade_deexcite.cuh`. 3,584 four-momentum components and 896 draw counts from `G4FermiPhaseSpaceDecay::Decay`, **all bitwise**, over 6 body counts from two to eight x 4 parent masses x 8 ladder phases - a DIRECT comparison, because that class is public and default-constructible. BIC is the only class in 11.1.1 that instantiates it (P3's `fermi_breakup.cuh` records that the Fermi break-up model itself does not), and it is reached only for an all-neutron residual nucleus. **Finding:** `BetaKopylov`'s rejection loop has NO iteration guard, and the eight-value prescribed cycle every other sweep in this package uses hangs it - measured, the dump ran 338 rows and stopped dead on the five-body case (V157); that one sweep now uses a 64-value ladder and the port carries a guard Geant4 does not. The exciton count handed to the precompound model is `theCapturedList.size()` and NOT particles-minus-holes; the `excitons-holes` beside it is commented out. `DecayVoidNucleus` invents two MeV per nucleon when the remnant is below threshold, which the source's own comment calls a cheat. **Since P20** it hands the Kopylov momenta to theCapturedList in the order nucleons were CAPTURED, as Geant4's vector holds them, and not in the order the port's pool made them (`CascadeTrack::captured_seq`; docs/RISK.md V213). **Refused by name:** the `G4HadronicException` in `DeExcite`'s A == 1 arm, which a kernel cannot throw |
| **G4BinaryCascade::StepParticlesOut** and **CorrectFinalPandE** (P9d) | y | **P** | `bic/cascade_finish.cuh`. 17 assertions on `CorrectFinalPandE`, which is where the checkable content is: the scale factor is `max(0.98, pInCM/|pFinals|)`, so it is either exactly 1 or in [0.98, 1), every final's momentum is scaled by exactly it, and every final's INVARIANT MASS is preserved because the new energy is built from the track's own lab `mag2()` and not from its PDG mass. **The 0.98 is a FLOOR, not a tolerance:** an outgoing set carrying more than about 2% too much momentum is corrected by 2% and no more, and the imbalance survives - `Propagate` calls the function up to five times while the excitation energy is negative, and drops the event if that is not enough. `StepParticlesOut` steps by the soonest exit time TIMES 1.2 (a step to exactly the intersection leaves the track on the surface, where `GetSphereIntersectionTimes` reports a miss and the loop would not advance), re-runs `FindCollisions` after 100 barren steps, and after 100 of those resets abandons whatever is left into the final state uncorrected. **Refused by name:** nothing |
| **G4BinaryCascade::FindCollisions**, **FindDecayCollision**, **FindLateParticleCollision** and **ApplyCollision**, with `G4Scatterer::GetCollisions` and `G4CollisionInitialState`'s target collection (P9d) | y | **P** | `bic/cascade_find.cuh`. 22 structural assertions - neither function has an oracle of its own, because every number in them comes from a piece compared elsewhere and `G4BinaryCascade` exposes neither, so what is checked are the facts a plausible port would get silently wrong: `theImR`'s order (decay, absorption, scatterer - and the decay is the only one that draws a uniform); that a RESONANCE with a nucleon target is in charge of NEITHER composite, so the only thing that can happen to it inside the nucleus is its own decay; the target collection's size, 0 for a decay, 1 for a scattering, 2 for an absorption; and the buffer cache reusing a slot per pair of definitions and refusing rather than overwriting when it is full. **The four differ in what the products INHERIT:** an elastic final state makes COPIES of the entrance tracks - keeping position, formation time, state and the `theNucleon` pointer that makes `Hit()` mark the nucleon - where a resonance-production one makes new tracks at the entrance positions with no nucleon. **Refused by name:** nothing new |
| **G4BinaryCascade::DoTimeStep**, **UpdateTracksAndCollisions**, **CorrectBarionsOnBoundary** and `G4KineticTrack::UpdateTrackingMomentum` (P9d) | y | **P** | `bic/cascade_step.cuh`. 160 counter comparisons EXACT and 144 corrections at 3.6e-14, over 4 nuclei x 2 directions x 5 crossing sets. **Finding:** a resonance crossing INTO the nucleus is charged at the proton mass and the same resonance crossing OUT at the neutron mass - 1.293 MeV apart, in a term divided among the simultaneous crossings and added to each one's energy (V156). The two failure branches undo the Coulomb barrier in opposite directions, and a pion that cannot get out is left entirely uncorrected. The cascade's four track lists became ONE POOL with a tag per track, because Geant4's identity is a pointer and `G4CollisionManager` holds one per scheduled collision: a list that shifted on removal would invalidate every collision in it. `DoTimeStep` itself is validated through `Propagate`. **Refused by name:** nothing |
| **G4BinaryCascade::Absorb** and **Capture**, with **G4Absorber::WillBeAbsorbed** and **G4RKPropagation::GetBarrier** (P9d) | y | **P** | `bic/cascade_capture.cuh`. 96 capture verdicts and 1,263 absorption predicates EXACT, 32 captured energies at 9.8e-16, over 4 nuclei x 8 synthetic secondary lists. **Findings:** `Absorb()` cannot absorb anything - `theCutOnPAbsorb` is 0 MeV and the predicate is a KINETIC energy below it, so it is false for every track that has ever existed and the whole of `G4Absorber` is dead code in 11.1.1; and `Capture()` is all-or-nothing, decided by the MEAN energy of every nucleon inside against 0.2*`theCutOnP` = 9 MeV, because the `if(energy < theCutOnP)` that would have separated the slow ones and the `particlesAboveCut==0 &&` that used the result are both commented out upstream. **Refused by name:** `G4Absorber`'s four functions, with the constant that makes them unreachable measured rather than assumed |
| **G4BinaryCascade::CheckPauliPrinciple**, **CorrectShortlivedPrimaryForFermi** and **CorrectShortlivedFinalsForFermi**, with **G4RKPropagation::GetField**'s map default (P9d) | y | **V** | `bic/cascade_collision.cuh`. 1,200 Pauli verdicts EXACT and 3,600 threshold components at 3.8e-15, over 5 nuclei x 12 radii x 2 nucleons x 10 momenta; 366 of the rows block. The function is private, so `write_imr_pauli` re-expresses it from the three public ingredients the source names, in the arithmetic the source writes. The block is against the nucleus AS BUILT and not the current one, the energy uses the product's ACTUAL mass, and the `return false` inside the loop is commented out upstream so every product is examined. The two Fermi corrections branch on the CODE - `abs(pdg) > 1000 && != 2112 && != 2212` - which makes an ANTI-nucleon one of them and a pion not; 8 assertions pin that. **Refused by name:** nothing |
| **G4BinaryCascade's state**: the four track lists, `BuildTargetList`, `BuildLateParticleCollisions`, `GetIonMass`, `GetFinal4Momentum`, `GetFinalNucleusMomentum` and `GetExcitationEnergy` (P9d) | y | **P** | `bic/cascade_state.cuh`. 6,670 ion masses over the whole (Z, A) triangle a cascade can leave behind, **bitwise**, plus 7 branch assertions for the three arms of `GetIonMass` that read no table - a charge above the mass number falls back to A PROTONS, a neutral remnant to A neutron masses - and for `theCutOnP` always coming out at 45 MeV (V72). The rest of the file is state that only `Propagate` can exercise, and it is validated there. **Refused by name:** the `GetPrimaryProjectile()` branch of `BuildLateParticleCollisions`, which is non-null only when a high-energy generator owns this cascade; QBBC's BIC is standalone |
| **G4Scatterer::Scatter** and **G4CollisionComposite::FinalState**'s dispatch through the whole tree, with **G4ConcreteMesonBaryonToResonance::GetOutgoingParticle** and **G4VAnnihilationCollision::FinalState** (P9d) | y | **V** | `bic/im_r/collision_final_state.cuh`. 1,970 product identities and 985 draw counts EXACT, 3,940 four-momentum components at 3.4e-15, over 9 pairs x 9 energies from 50 MeV to 5 GeV x 8 prescribed phases, with a tilted projectile and a moving target so that every rotation and boost in every leaf is live. The selection is THREE deep and each level draws its own uniform against a different kind of number - the top and middle levels read 32-point buffers and the concrete channels are evaluated at the tracks as given - so a port that flattened the tree would match the distribution and diverge on the event. **Finding:** destroying one `G4Scatterer` empties the static channel list for every later one, and `G4BinaryCascade` builds two and deletes both (V155); the port cannot have it, because the table and the buffers are the caller's. **Refused by name:** nothing |
| **G4KineticTrack's resonance machinery** - the decay tables themselves, `G4SampleResonance::GetMinimumMass`, `theActualWidth[]` with `G4Integrator::Simpson` and the four integrands, `EvaluateTotalActualWidth`, `SampleResidualLifetime` and the K0 -> K0S/K0L substitution (P9d) | y | **V** | `bic/im_r/decay.cuh` over `im_r/decay_tables.hh`, generated by `tools/extract_bic_decay.pl`. 7,158 table fields, 638 minimum-mass recursions, 17,118 actual widths, 48 substitutions and 2,160 residual lifetimes - **all bitwise** except the lifetimes at 3.6e-16, one ulp from deriving hbar as `hbarc/c_light` the way CLHEP does. The species set is the TRANSITIVE CLOSURE of the UNION of THREE seed groups under "is a decay daughter of" - the cascade's production set, FTFP's 27 short-lived species (docs/HADRONIC_PLAN.md section 9.3), and every hadron Geant4 marks NOT short-lived: **178 species, 702 channels**, 95 of them short-lived. It has to be a closure, because N(1520) decays to a Delta; the third group is there so that `KineticDecayRefusal::unknown_species` means what it says - without it the engine reported eta', Omega-, the anti-Xis and every charm and bottom hadron as unknown, where Geant4 walks past them in silence (P11d measured that a caller obeying the flag would refuse eta' at 0.011% of FTFP's pion-beam products). The decay tables come from Geant4's own `G4DecayTable` through the oracle rather than from a source array, because `G4ExcitedBaryonConstructor::CreateDecayTable` assembles them at run time - the extractor's header says so and its assertions are structural. **Findings:** ten species' branching ratios do not sum to one and two are cascade resonances (V148); two of the four width branches cannot be reached and both carry defects (V149); building a track from a K0 draws a random and changes the particle (V150). **Refused by name:** `G4Integrator`'s adaptive methods, which G4KineticTrack cannot reach. Four-daughter channels are NOT refused - the closure has four of them (f2(1270) -> 4 pi twice, and the two Lambda_b), the width branch is `BR * PDGWidth` as Geant4 does for anything that is not two or three daughters, and `ManyBodyDecayIt` handles the kinematics in the row below |
| **G4KineticTrack::Decay**, **G4GeneralPhaseSpaceDecay** (`DecayIt`, `OneBodyDecayIt`, `TwoBodyDecayIt`, `ThreeBodyDecayIt`, `Pmx`), **G4SampleResonance::SampleMass** and the `G4DynamicParticle` energy-momentum round trip every product goes through (P9d) | y | **V** | `bic/im_r/decay.cuh`. 10,226 product identities and 5,113 draw counts EXACT, 20,452 four-momentum components at 4.5e-16, over 51 resonances x 3 actual masses x 2 parent momenta x 8 prescribed phases - 4,486 two-body products, 579 three-body and 48 four-body. The components are judged against the product's own energy, because a decay product's lab momentum crosses zero as the boost cancels the CM momentum and a relative comparison there divides an ulp by a cancellation. **Findings:** the products come back in the REVERSE of the order the phase space made them, which is the order the cascade's track list then takes (V151); two normalisations inside the three-body kinematics divide by a vector that is already unit (V152); and the K0 substitution runs again on every decay product, so a Lambda K0 channel draws one extra uniform after the kinematics (V150). `ManyBodyDecayIt` is in too, for f2(1270) -> 4 pi, the only four-daughter channels in the closure - and it reads the daughters' PDG masses where the two- and three-body forms read the sampled ones. **Refused by name:** nothing; `G4DecayProducts`' own bookkeeping is a container and not physics |
| **G4DecayKineticTracks** and the CONTRACT HEADER for the shared decay engine (P9d) | y | **V** | `bic/kinetic_decay.cuh` - the one file a caller outside `bic/` includes, in the shape of `bic/nucleus/nucleus_model.cuh`: plain structs in, plain structs out. 1,134 list shapes and draw counts, 1,134 bookkeeping fields and 1,512 four-momentum components over 7 lists x 8 phases, **all bitwise** but the momenta at 4.1e-16. Built once for two callers on P11c's measurement (docs/HADRONIC_PLAN.md section 9): `G4DecayStrongResonances::Propagate` and `G4GeneratorPrecompoundInterface::Propagate` both open with this pass, and its absence was the ONLY refusal in 52 of FTFP's 96 sweep points, 80% of its ion events and 32% of its sub-GeV anti-nucleon ones. The list-level loop is where the ORDER is decided - it walks a list that grows, appends daughters at the end, and compacts - and that order is the cascade's track list and therefore every later random (V151). **Refused by name:** nothing; a species the table does not carry sets `unknown_species` and is left alone rather than guessed at |
| **G4MesonAbsorption** (`GetCollisions`, `GetTimeToAbsorption`, `AbsorptionCrossSection`, `FindAndFillCluster`, `GetFinalState`), **G4BCDecay** and **G4BCLateParticle** (P9d) | y | **V** | `bic/im_r/absorption.cuh`. 3,416 scheduling verdicts, 582 collision times, 1,749 cluster decisions, 1,728 outgoing components and 648 identities and draw counts, **all bitwise**. The verdicts come from an impact-parameter scan - 8 pairs x 7 energies x 61 offsets in 0.025 fm steps - because `GetTimeToAbsorption` and `AbsorptionCrossSection` are both private and the only door open is the geometry that uses them: `distance <= sigma/pi` flips at one offset, so the scan measures the cross section. **Findings:** the cross-section table is read at `it[-2]` whenever a pi- lands in the second argument, because an `!=` stands where an `==` was meant, and the out-of-bounds values cancel algebraically to exactly `it[1]` - confirmed against Geant4 at 1.96 mb (V153, latent: `FindCollisions` always passes the pion as the projectile); and the absorbing pair's second nucleon is chosen by the smallest `|r1 + r2|`, a sum where a distance would be a difference, so it is the FARTHEST candidate and not the nearest (V154). **Refused by name:** `G4MesonAbsorption::GetCollision`, declared public and never defined or called anywhere in 11.1.1 |
| **G4CollisionMesonBaryonToResonance** (its 25 `G4ConcreteMesonBaryonToResonance` channels and their shared `IsInCharge`), **G4CollisionMesonBaryon**'s buffered total over both components, and `G4CollisionComposite::FinalState`'s selection between them (P9d) | y | **V** | `bic/im_r/collision_meson.cuh`. 3,000 partial cross sections, 3,000 buffered totals and 24,000 selections, **all bitwise**, over 5 pion-nucleon pairs x 300 kinetic energies from 10 MeV to 3 GeV x 8 prescribed phases, plus 160 structural node checks. All 25 channels share one generic-type `IsInCharge`, so the composite sums all 25 for every pair and what separates them is the cross section alone: `NormalizedClebsch` returns 0 where the isospin forbids the state, and that - nothing else - is what stops `GetOutgoingParticle` throwing (docs/RISK.md V110). The tree is two buffers deep and the outer one loses its top node, because the inner buffer returns zero at its own last grid point: docs/RISK.md V112. The sweep runs to 3 GeV and not 1.5 because the elastic partial is identically zero below 1865 MeV (V107) and a shorter one could not tell a buffered elastic from a raw one - MEASURED: it passed 1,500 of 1,500 with the elastic wrongly buffered. A sixth pair, pi+ Delta++, carries the disagreement between the two components' `IsInCharge`: parton count accepts it and generic type does not, so the composite is elastic-only there and its total is ZERO at every energy up to 1120 MeV - docs/RISK.md V113 |
| `G4Scatterer::Scatter`, `GetCollisions`, `GetFinalState`; G4ResonanceNames' name-to-particle map and G4PartialWidthTable's label map, which the port replaces with the column indices `tools/extract_bic_imr.pl` resolves at extraction time | y | **-** | not ported. Everything else this row used to list - the to-resonance composite and its selection, G4XAnnihilationChannel, the six `G4CollisionNNTo*` channels and the 306 `G4Concrete*` under them, G4VScatteringCollision, G4BaryonWidth, G4BaryonPartialWidth - is in the rows above |
| **G4BinaryCascade::Propagate**, **DeExcite** and **ApplyYourself** with both of its retry loops - the whole cascade, end to end (P9d) | y | **V** | `bic/cascade_propagate.cuh` over the fifteen layers below it, and `bic/binary_cascade.cuh` for the two loops around it. **Forty cascades reproduced EXACTLY** - {p, n, pi+, pi-} at 400 and 800 MeV on C12, O16, Al27, Fe56 and Pb208 - 729 structural comparisons with none wrong (impact-parameter tries, uniforms consumed, product count, every product's PDG, its `IsParticipant()` flag and its creator id, and the fragment's A, Z, holes, particles and charged), 612 four-momentum components at 8.7e-14 of the product's own energy, 380 fragment quantities at 5.1e-16. The oracle is a **TAPE**: `ref/dump/dump_bic.cc` calls the PUBLIC `G4BinaryCascade::Propagate` with a nucleus it built, under CLHEP's HepJamesRandom wrapped to record every value it serves, and the test replays it - so the DRAW COUNT is part of the comparison and a port one uniform out of step fails on its very next number. Measured: shifting the tape by one changes the number of impact-parameter tries from 2 to 8, the fragment from A=10 to A=11 and a product energy by a factor of 7. The precompound exit is a parameter, called behind `__noinline__`, and the dump replaces it with a model that records the fragment and returns nothing, so what is compared is the cascade and only the cascade. **Findings:** `IsParticipant()` returns true for a track with no nucleon (V163); `GetSpherePoint` starts the projectile 1.5 radii back where its own comment says 1 (V162). **Refused by name:** `FillVoidNucleusProducts`, the destroyed-nucleus branch, 180 lines of ad-hoc corrections with a `G4UniformRand()` in them (ported by P20 - its own row below); `Propagate1H1`, the A == 1 arm, which is a separate 230-line single-nucleon reaction and is what leaves water incomplete (ported by P18 - its own row below); `HighEnergyModelFSProducts` and the late-particle arm, reachable only from a high-energy generator |

**THE REGISTER AND STACK COST**, `nvcc -arch=sm_86 -Xptxas -v` on `tests/test_bic_apply.cu`,
which instantiates both entry points as `__global__` probes that are never launched - for V52's
reason, that a `__host__ __device__` template only ever called from the host is never compiled
for the device at all:

| kernel | registers | stack frame | spill st/ld | cmem[0] |
|---|--:|--:|---|--:|
| `bic_apply_probe` (`G4BinaryCascade::ApplyYourself`) | 255 | **56,816 B** | 184 / 200 | 696 |
| `bic_blir_probe` (`G4BinaryLightIonReaction::ApplyYourself`) | 255 | **63,088 B** | 80 / 88 | 744 |

`TransportEngine::Upload` and `b1_gpu_sched.cu` both set `cudaLimitStackSize` to 16,384. **63,088
is not 16,384**, and a kernel that calls either entry point under that limit overflows its stack
and surfaces as an illegal memory access from an unrelated API call. That is a WIRING
constraint, not a cascade bug, and docs/RISK.md **V183** sets out the three ways out and what
each costs. For scale, `run_step_hadron` is 4,592 B and `run_step_neutral<kNeutron>` is 7,264 B.
| **G4BinaryCascade::ApplyYourself** above `theBCminP` - THE CAMPAIGN, against `bic_apply.csv` (P9d) | y | **V** | `bic/binary_cascade.cuh`. Sixty cascade cases at **20,000 events each** - {p, n} at 100, 400, 800 and 1400 MeV and {pi+, pi-} at 200 and 800 MeV, on C12, O16, Al27, Fe56 and Pb208 - plus the eighteen sub-threshold cases this file started with, 1.96 million events in all. Sixty cascade cases at **20,000 events each** - {p, n} at 100, 400, 800 and 1400 MeV and {pi+, pi-} at 200 and 800 MeV, on C12, O16, Al27, Fe56 and Pb208 - plus the eighteen sub-threshold cases this file started with, 1.96 million events in all. **12,930 species yields, worst 3.892 sigma; 4,197 species kinetic energies, worst 3.759; 97 multiplicities, worst 3.662** - against a 5-sigma bound and an expected maximum near 3.9 for 12,930 draws. The summed (Z, A) of the products and the status verdict are EXACT in all 98 cases. Balance: on the compound path 1.6e-6 MeV against the oracle and 2.0e-10 MeV per event against the port's own compound, the ulp; on the cascade path 0.160 MeV and 3.6e-3 MeV per event, and the second is the one that matters - the port's own per-event balance is 9.1e-12 MeV on a 12 GeV sum, so the 0.160 is Geant4's own mean sitting that far from (beam + target mass) on the four carbon cases at 800 MeV, 1.3e-5 of the energy in the event. 524 events of 1.96 million are refused, 0.027%, and the by-name tally says which: 109 are `FillVoidNucleusProducts`, the destroyed-nucleus branch, and the rest are P6's own (since P20 the branch is answered, its own row below, and nothing is refused by name). **Water** is in the brief and is not a row: a material is not a target, the framework samples an ELEMENT per interaction, and water offers hydrogen and oxygen - O16 is here and H1 is `Propagate1H1`, refused by name, so water is answered for its oxygen and refused for its hydrogen (until P18, whose `Propagate1H1` row below answers the hydrogen). **Findings while wiring it:** a cascade product carries a PDG code and the framework wants (Z, A) as well, and with those left at zero every proton and neutron the cascade emitted was filed under (Z=0, A=0) - `n46_C12` came out 1,726 neutrons short at 30 sigma; and the test's own species key split on `a > 0`, which put every Lambda in the neutron bucket while the oracle's Lambda rows went to a key of their own, reading "port 0, g4 128" at 11 sigma on five pion cases for a species the port had right |
| **G4BinaryCascade::Propagate1H1** - the A == 1 arm, a nucleon or charged pion on HYDROGEN, with `ApplyYourself`'s two loops around it (P18) | y | **V** | `bic/propagate_1h1.cuh` (the body: the target nucleon at rest, the 200-try loop around `theH1Scatterer->Scatter` that ends only on a short-lived product, the decay pass over a list that grows while it is walked, the products with `theBIC_ID` and the parent resonance) and `apply_yourself_h1` in `bic/binary_cascade.cuh` (the loops, a one-nucleon `G4Fancy3DNucleus` and a `GetSpherePoint` per outer turn, the packaging). **320 events reproduced EXACTLY** on a recorded HepJamesRandom - {p, n, pi+, pi-} at 100, 400, 800 and 1400 MeV on H1, 20 each, from before the Init to the last decay: 6,534 structural comparisons with none wrong (uniforms consumed, status, secondary count, PDG, creator id, parent resonance and its keV-rounded id), 3,076 four-momentum components at 9.6e-16 of the product's own energy, and 2,240 counts from the dump's replay of the body out of public pieces (the Init's uniforms, the sphere point's, the `Scatter` calls, the 200 running out, the decays) exact. **The campaign**, `bic_1h1*.csv`, the same 16 cases at 20,000 Geant4 events against 200,000: 83 species yields worst 2.90 sigma, 79 kinetic energies 2.07, 16 multiplicities 1.76, 238 events-per-parent-resonance rates 3.11, 16 elastic-return rates 0, and a 22-point scan of the elastic-return fraction from 300 to 700 MeV worst 1.14; per event and with no oracle, energy 3.5e-11 MeV and momentum 9.8e-11 MeV over 3.2 million events, charge and baryon number exact. `IsShortLived`, which the loop turns on, is Geant4's for all 78 species the scatterer can make on a nucleon target. **Finding:** below about 490 MeV a proton's inelastic interaction on hydrogen comes back as the 200th ELASTIC scatter - `Propagate1H1` rejects elastic outcomes and `G4CollisionNN` has no resonance cross section there, while `G4ParticleInelasticXS` has an inelastic one from 261 MeV (docs/RISK.md V204). **Refused by name:** a `Decay()` returning the null `Propagate1H1` dereferences, the scatterer's charge-balance FatalException and the capacities - 0 of 3,640,000 events |
| **G4BinaryCascade::FillVoidNucleusProducts** - the destroyed-nucleus branch of `Propagate`, reached by both entry points (P20) | y | **V** | `bic/cascade_void.cuh`, called from `propagate` where `Propagate` calls it (G4BinaryCascade.cc:519): the final state's decay pass with every track of it `NewlyAdded`; the collisions still on the manager drained in time order, each scheduled decay's `Decay()` DRAWN and its products dropped unless it made exactly one; the secondary list's decay pass; `theMomentumTransfer` shared over the secondaries and the captured through `Update4Momentum`; what is left of the energy shared over the remaining target nucleons, or - when that is not positive or there are none - the `(0.1 + 5U) MeV` draw and every product's kinetic energy scaled, REFUSED past 20% with the imbalance kept (docs/RISK.md V213); and up to ten reverse passes of the momentum correction that stop under 0.1 MeV/c. theCapturedList is walked in CAPTURE order (`CascadeTrack::captured_seq`, in padding the struct already had), which `DecayVoidNucleus` now uses too. **THE TAPE** (`tests/test_bic_void.cu`): 191 events of the two public `ApplyYourself`s on a recorded stream - twenty per case of {p, n} at 1400 and {pi+, pi-} at 800 MeV on C12 and of C12 on C12 at 1000 and 200, alpha on C12 at 1000 and alpha on H1 at 1000 MeV/nucleon; the eleven events of 345,457 ion reactions on hydrogen whose collision drain drew a decay, which none of the others does; and twenty with two or more captured nucleons, one of them out of pool order - 7,536 structural comparisons exact (uniforms consumed, the exit, the list sizes and (currentA, currentZ) Geant4 was left with, every secondary's PDG and creator id, and the drain's count of decays drawn, which the dump reads with a `G4BCDecay` of its own in place of `theDecay`), and four-momenta at 8.5e-14 of the product's own energy on the nucleon path, 4.3e-14 on the ion path and 4.4e-14 for the branch's OWN output on the ion path, read where `Interact` receives it through a `G4BinaryCascade` whose virtual `Propagate` keeps a copy. On the nucleon path the event's energy deficit EQUALS the branch's own residue to 5.5e-12 MeV. **THE CAMPAIGN** (`tests/test_bic_apply.cu`): P9e's three cases that refused more than 1 in 100 - C12 on C12 at 1000 and 200 and alpha on C12 at 1000 MeV/nucleon - are compared like the rest, nine ion-on-hydrogen cases are new, nothing in either campaign is refused by any name, and the branch's RATE per case is compared with Geant4's own count (`bic_void_rates.csv`, read with `VoidPeek` from the same events as the species rows): 35,615 events through it in the port against 35,702 in Geant4 over 127 cases, worst 2.98 sigma (p at 800 MeV on C12, 3 against 16); on the 101 nucleon-arm events the deficit equals the residue to 5.5e-12 MeV. **Found by it, and P9e's:** `DeExciteSpectatorNucleus` boosts the projectile fragment by `momentum`, what the cascaders left over, and P9e passed the spectators' sum - the same four-vector whenever the cascade conserves momentum, and this branch does not (V214). **Found by it, and Geant4's:** an ion on hydrogen that destroys its nucleus can leave up to 318 MeV/c of momentum the branch's passes could not restore, which the light-ion reaction's energy-only test lets through (V215). **Refused by name:** a scheduled decay whose `Decay()` returns the null the branch dereferences (`kCascadeVoidDecayNull`) - none in either campaign; and 39 of 20,000 Fe56 on Fe56 at 1 GeV/nucleon, destroyed-nucleus events that overflow a buffer of the light-ion reaction (its final state holds 128) and are refused as `capacity` |
| G4BCDecay, G4BCLateParticle, G4BCAction, G4RKFieldIntegrator, G4Absorber, G4MesonAbsorption | y | **-** | not ported; they are reached only from `Propagate` |

Constants no run can be asked for - `theBCminP`, the four `theCutOnP` assignments and the mass
thresholds they are compared against, `theCutOnPAbsorb`, the ten optical coefficients, the field
table's 0.3 fm step, the driver's safety factor and step budget, the C12 cluster geometry - are
checked by `tools/extract_bic_constants.pl`, which asserts the Geant4 SOURCE still says exactly
them. 93 checks. A test that compared the port's copy against a literal in the test would be
comparing a copy with itself, which is docs/RISK.md V52; this is V41's form instead.

Tests: `test_bic_nucleus.cu` (8.6 s), `test_bic_apply.cu` (11 s) and `test_bic_imr.cu` (P9b, 0.5 s;
391,331 comparisons; every cross section, every angle and every interaction time
bitwise, the elastic final states to 2.4e-15 at worst). Device probes, never
launched, `-arch=sm_86`: `bic_nucleus_probe` 82 registers / 168 bytes stack, `bic_rk_probe` 156 /
720, `bic_apply_probe` 255 / 10,080, `bic_blir_probe` 255 / 10,112, `bic_imr_probe` 122 / 48 with
no spills. The two at 255 are P6's `preco::deexcite` inlined whole - it alone reports 10,812 bytes
of spill stores - and are the first time the full de-excitation chain has been compiled for a
device. The cross sections and the angular distributions cost almost nothing beside it: the whole
im_r_matrix arithmetic in one kernel is 48 bytes of frame, because the tables are `static const`
arrays in constant/global memory and nothing is copied into a local.

`test_bic_1h1.cu` (P18, two minutes, 3.64 million port events) is the hydrogen arm's: the tape,
the campaign, the scan and the per-event conservation in the `Propagate1H1` row above.
`test_bic_void.cu` (P20, two seconds, 191 taped events) is the destroyed-nucleus branch's tape,
in the `FillVoidNucleusProducts` row; its campaign is `test_bic_apply.cu`'s.

One finding here belongs to P3 and is filed where P9's oracle found it: `G4PhotonEvaporation`
creates one electron rest mass out of nothing per conversion electron, 511 keV, because the
atomic binding energy that should pay for it is a local initialised to zero. docs/RISK.md V76.

#### 2.1.11 FTFP: the tuned parameters and the Lund string fragmentation (P11, first half)

The bottom half of QBBC's FTFP arm: `G4FTFParameters`, which is a large table of tuned constants
plus the hadron-nucleon cross sections every FTF interaction samples its impact parameter from;
the whole of `G4LundStringFragmentation` - one excited string in, a list of hadrons out; and
`G4ExcitedStringDecay` over it, which fragments a LIST of strings, redraws every short-lived
product's mass from a Breit-Wigner and corrects the energy-momentum balance that redrawing
breaks. The entry point of the package, `ftf::apply_yourself`, does **not** exist yet:
`G4FTFModel`, `G4FTFParticipants`, `G4DiffractiveExcitation` and `G4TheoFSGenerator` are the top
half and are not written, so nothing in the port yet PRODUCES a string for this code to
fragment. What is here is exact against Geant4 11.1.1 and has no caller.

**Why the exact half is exact.** The same technique as 2.1.4's: `ref/dump/dump_ftf.cc` installs
an eight-value uniform cycle as CLHEP's engine, so every sampler and the whole fragmentation
chain become deterministic functions of (inputs, phase), and every row carries **the number of
deviates the call consumed** as well as its answer. That count is half the comparison - a
transcription can produce the right hadron from the wrong number of random numbers, and then
every later hadron in the event is wrong. It is how the K0 substitution in `G4KineticTrack`'s
constructor was found: a `kaon0` becomes a K0S or a K0L on a coin toss, that toss spends a
deviate, and a port that substitutes the species without spending it shifts the entire remaining
stream by one.

| Geant4 class | | Where |
|---|:--:|---|
| **G4FTFParameters** (constructor for all five projectile classes, every getter, `ProcParams[5][7]`, `GetProcProb`, the profile functions, the nuclear-destruction parameters) | **V** | `ftf/ftf_parameters.cuh`. `InitForInteraction` draws no random number, so the oracle has no phase axis: 1,716 rows x 66 columns (22 projectiles x 6 targets x 13 momenta), 21,780 `GetProcProb` points over a rapidity grid that crosses every `Ymin` including the -100 and 1000 sentinels, 8,748 profile-function points. Worst 4.4e-16. **Refused by name:** hyperon projectiles (Lambda, Sigma+-, Xi-), because `G4HadronNucleonXsc::HyperonNucleonXscNS` is `P` in 2.1.1 - 4,920 oracle rows tallied as refusals. An ANTI-hyperon is not refused: Geant4 overwrites both cross sections in the Arkhipov block, so the refused branch never reaches the answer, and the port defers the refusal until after that block. docs/RISK.md V86 |
| **G4VLongitudinalStringDecay** (`SetMinMasses` and its six tables, `SampleQuarkFlavor`, `SampleQuarkPt`, `CreatePartonPair`, `QuarkSplitup`, `ProduceOneHadron`, `PossibleHadronMass`, `SetMinimalStringMass`, `IsItFragmentable`) | **V** | `ftf/lund_tables.cuh`, `ftf/string_decay.cuh`, `ftf/lund_fragment.cuh`. All 1,510 table entries, 9,000 `SetMinimalStringMass` triples including the DiQuark-AntiDiquark re-arrangement arm, the samplers at 8 phases each with their draw counts. The three index errors in `SetMinMasses` are transcribed as written and asserted by name - docs/RISK.md V85 - and `Kappa` is 1e30 for the reason V87 gives |
| **G4HadronBuilder** (`Build`, `BuildLowSpin`, `BuildHighSpin`, `Meson`, `Barion`) | **V** | `ftf/hadron_builder.cuh`; all 8,800 (parton, parton, phase) triples the tables can reach x 3 entry points, PDG code and draw count, worst 0. The 61 charmed and bottom substitutions are REACHABLE - `EnableBCParticles` is 1, so `SampleQuarkFlavor` draws a c or a b once in four thousand splits - and are checked |
| **G4LundStringFragmentation** (`FragmentString`, `Loop_toFragmentString`, `Splitup`, `SplitEandP`, `SplitLast`, `SampleState`, `GetLightConeZ`, `Sample4Momentum`, `StopFragmenting`, `DiQuarkSplitup`, the four last-splitting enumerations, `lambda`) | **V** | `ftf/lund_fragment.cuh`, entry point `ftf::ftf_fragment_string()`. 19 string cases x 2 directions x 8 phases, hadron by hadron: species, four-momentum, formation time and the event's total draw count, worst 9.1e-14. The final-state ENUMERATION is dumped as well as the sampled index (`ftf_laststates.csv`), because `SampleState` collapses up to 350 weighted states to one number and a weight change of a few per cent moves no index - measured, and invisible at 20,000 events too. Statistically: 19 cases x 20,000 strings, species counts and multiplicities, worst 3.6 sigma against a 5-sigma gate; at 200,000 a side every case agrees to 0.16% (docs/RISK.md V88) |
| G4FragmentingString (all four constructors, `TransformToAlignedCms`, `TransformToCenterOfMass`, `LorentzRotate`, the light-cone accessors) | **V** | `ftf/fragmenting_string.cuh`. The redundancy in the state is reproduced rather than derived: `Pplus` after a `SetPleft` is `(Pleft+Pright).plus()`, which is not the same double as `Pleft.plus()+Pright.plus()` |
| CLHEP `HepLorentzRotation` (`set(bx,by,bz)`, `rotateY`, `rotateZ`, `inverse`, `vectorMultiplication`), `Hep3Vector::phi`/`theta` | **V** | `ftf/lorentz.cuh`. Transcribed as a MATRIX and not as `boost()` + rotations: composing then applying is a different order of products, and the difference is at the last bit of every hadron momentum, which is the size the oracle compares at |
| `G4KineticTrack`'s constructor, the one line of it that is physics | **V** | the kaon0 / anti_kaon0 -> K0S or K0L coin toss, in `ftf/lund_fragment.cuh`. The masses are equal to the last bit, so it changes no kinematics - only the species and the stream |
| **G4ExcitedStringDecay** (`FragmentStrings`, `FragmentString`, `EnergyAndMomentumCorrector`) | **V** | `ftf/string_fragmentation.cuh`, entry point `ftf::ftf_fragment_strings()`. 8 string-vector cases x 8 phases: every hadron's species, four-momentum, invariant mass and formation time, and the event's draw count, all exact but the momenta at 3.9e-13. The corrector is dumped SEPARATELY and driven directly (`ftf_corrector.csv`, 8 cases including all four of its early returns, worst 0) because it is a 500-iteration fixed point and a transcription that reaches the same answer by a different route is right while one that never ran is not. Statistically 8 cases x 20,000 events on species, multiplicity and **the energy balance** - a histogram of log10 of the relative energy error, which is where a port that skipped the correction shows up: 99% of Geant4's events land in the -6 bin, and the perturbation that raises the `perMillion` trigger to 1e-2 moves 9,070 of them to -3 (95 sigma) |
| G4SampleResonance (`SampleMass`, `BrWigInt0`, `BrWigInv`), and `GetMinimumMass` as a column | **V** | same file; 2,728 sampled masses with their draw counts at worst 0, over the zero-width arm, the `minMass > maxMass` protection and every short-lived particle in the table with the arguments `FragmentStrings` passes. `GetMinimumMass` is recursive over decay tables and is **not** transcribed: it is `minmass` in `data/ftf_hadrons.hh`, dumped from Geant4 and compared here against the oracle's own argument - 1,670 points - so the column is load-bearing rather than decorative |
| `G4ExcitedString` (`Get4Momentum`, `LorentzRotate`, `IsExcited`) | **V** | `ftf::ExcitedString` in the same file, with the NOT-EXCITED case (a string that carries a hadron rather than a parton pair) and the kinky-string third parton refused by name (`kKinkyStrings`) |
| **G4FTFModel**, G4FTFParticipants, G4DiffractiveExcitation, G4ElasticHNScattering, G4DiffractiveSplitableHadron, G4FTFAnnihilation, G4VPartonStringModel, G4InteractionContent, **G4TheoFSGenerator** | **P** | written by P11b - see 2.1.11b below. `AdjustNucleons` came in with P11c and the strong-resonance decay with P11d part 2, so the only thing left refused in this group is the anti-nucleus hand-over, and that is P6's `GeneratorRefusal::anti_nucleus` |
| G4QGSModel and the QGS string arm | **-** | refused by name: not in QBBC's FTFP chain, and 2.1.4's note on the null `GetPrimaryProjectile()` (docs/RISK.md V50) is why it must stay refused rather than half-built |

Tests: `test_ftf_params.cu` - 152,576 exact comparisons, worst 4.4e-16, 4,920 rows refused by
name. *(P23b, measured on this tree: 179,384 comparisons and 0 rows refused - the hyperon rows
have run since P11c wrote `HyperonNucleonXscNS`, the K0L rows with them.)* `test_ftf_lund.cu` - 70,555 comparisons, of which 26,400 are draw counts and 889 are
statistical z-scores. `test_ftf_strings.cu` - 11,254 comparisons over the layer above it, of
which 500 are statistical.

Device probes, never launched, `-Xptxas -v` on sm_52. `ftf_lund_device_probe`: **210 registers,
152-byte stack frame, 0 bytes spilled**, 213,047 bytes gmem for the tables, 6,160 bytes cmem[2];
`ftf_fragment_string` itself inlines to a 0-byte frame. `ftf_strings_device_probe`, which
instantiates the layer above: **236 registers, 56-byte stack frame, 0 bytes spilled**, 3,988
bytes cmem[2]. The per-string workspace is 33,320 bytes and the string-decay workspace that
contains it 53,816, both behind a pointer and one per TRACK rather than per string: the
350-entry final-state enumeration is 5,600 of the first and the three hadron lists 27,648, and
on the stack either would blow `Upload`'s 16,384-byte frame limit before the first string
fragmented.

#### 2.1.11b FTFP: the model that makes the strings, and the entry point (P11b)

The half P11 could not write. `ftf::apply_yourself` exists: a projectile and a nucleus in, a
vector of excited strings and a wounded nucleus out, then through P11's fragmentation and into
2.1.4's `Propagate`. The three stages are worth keeping apart because only the first two are
what anyone means by "the Glauber model":

1. **`G4FTFParticipants::GetList`** samples an impact parameter uniformly in a disc of radius
   `GetOuterRadius() + 2 fm` and marks every nucleon within `sqrt(Xtotal/pi/10)` of it. The
   whole test is `RadiusOfHNinteractions2 > b^2` - a STEP function, which is why
   `impact2/fermi/fermi` has to be two divisions and not one by fermi squared.
2. **`ReggeonCascade`** marks MORE nucleons - neighbours of the participants, at
   `Cnd exp(-b^2/R2nd)` - and gives them status 3. They collide with nothing; they exist so the
   residual is left with holes and an excitation. For a 10 GeV proton on lead they are 10.9 of
   the 14.6 wounded nucleons, so most of the residual's excitation comes from nucleons that
   never interacted.
3. **`PutOnMassShell`** gives every marked nucleon a transverse momentum and a light-cone
   fraction and rebuilds the whole system's kinematics in the c.m.s. This is where the nucleons
   go back ON their PDG mass shells - P9's nucleus leaves every one of them off-shell downwards
   (docs/RISK.md V50), and `G4DiffractiveExcitation::ExciteParticipants`' unconditional
   `toBePutOnMassShell` is the step that repairs it. A caller of `preco::propagate_residual`
   that skips it selects the QGS arm.

| Geant4 class | | Where |
|---|:--:|---|
| **G4DiffractiveSplitableHadron** (`SplitUp`, `ChooseStringEnds`, `Diquark`, `GetNextParton`), G4VSplitableHadron's two constructors | **V** | `ftf/splitable_hadron.cuh`. 37 hadron codes x 8 phases: both parton codes and the draw count, worst 0. **G4Parton's CONSTRUCTOR SAMPLES** - one uniform for the colour and, when `GetPDGiSpin()` is non-zero, a second for the spin projection - so a proton's SplitUp costs five deviates and not two. Nothing in FTF reads `theColour` or `theSpinZ`; only the draws matter, and only the draw-count column could have found it. docs/RISK.md V98 |
| **G4FTFParticipants** (`GetList` both arms, `SortInteractionsIncT`, `ShiftInteractionTime`), G4VParticipants (`Init`, `InitProjectileNucleus`), `G4V3DNucleus::ChooseImpactXandY`, G4InteractionContent | **V** | `ftf/participants.cuh`. Five REPLAYED nuclei (C, O, Al, Fe, Pb) x five projectiles x 8 phases: the impact parameter, the participant count, each participant's identity and interaction time, and the draw count - 1,460 comparisons, worst 0. The nucleus is replayed because `G4Fancy3DNucleus`'s rejection sampling shares no stream with Philox; P9's pattern. An interaction whose target nucleon was already hit gets `SetTarget(0)` in Geant4 and is reported here rather than dereferenced |
| **G4ElasticHNScattering** (`ElasticScattering`, `GaussianPt`) | **V** | `ftf/elastic_hn.cuh`. 12 constructed collisions x 8 phases: both four-momenta, both collision counts, the projectile's inherited creation time and position, the draw count - 1,536 comparisons, worst 0. The two collision counts are incremented BEFORE any test that can return false, so a failed elastic scattering still makes both hadrons look like participants |
| **G4DiffractiveExcitation** (`ExciteParticipants`, `_doChargeExchange`, `_doDiffraction`, `_doNonDiffraction`, `CreateStrings`, `ChooseP`, `GaussianPt`, `UnpackMeson`, `UnpackBaryon`, `NewNucleonId`) | **V** | `ftf/diffractive_excitation.cuh`. The same grid: both PDG codes (a charge exchange changes them), four-momenta, statuses, collision counts and draw count - 1,536 comparisons, worst 0, reaching all four arms. `M0projectile` is the PDG mass and not `Pprojectile.mag()` (the two `Uzhi Aug.2019` comments), which is what puts the nucleons back on shell. **Refused by name:** the kinky-string arm, unreachable because `Pt2Kink` is 0 |
| **G4FTFModel** (`Init`, `GetStrings`, `StoreInvolvedNucleon`, `ReggeonCascade`, `PutOnMassShell`, `ComputeNucleusProperties`, `GenerateDeltaIsobar`, `SamplingNucleonKinematics`, `CheckKinematics`, `FinalizeKinematics`, `ExciteParticipants`, `BuildStrings`, `GetResiduals`, `GaussianPt`) | **P** | `ftf/ftf_model.cuh`. No exact oracle - every path starts from a sampled nucleus - so it is checked statistically, below. `ExciteParticipants`' inelastic-rejection factor is an INTEGER division and reads as a smooth suppression: docs/RISK.md V99. **Both arms of `GetResiduals` are written**, and they are different algorithms: the high one boosts to the residual c.m.s. and shares over the INVOLVED nucleons, the low one shares over the ones that actually COLLIDED and un-hits the rest (docs/RISK.md V115). An **ANTI-NUCLEUS** projectile builds its strings too (P11c): the re-typing Geant4 does after `Init` changes only the PDG code the splitable carries, so a flag and a sign replace it and P9's `bic::Nucleon` needs no anti types (docs/RISK.md V117). **Nothing in this class is refused by name any more**; what stops an anti-nucleus is P6's own `GeneratorRefusal::anti_nucleus` at the hand-over. The annihilation branch of `ExciteParticipants` is written, `theAdditionalString` with it, and the participant pool carries 64 slots for it past the two nuclei |
| **G4VPartonStringModel::Scatter** (the rotation to z, the 1000-attempt loop, the string-vector assembly, the wounded-nucleus rotation to the lab, the unphysical-residual table, the `SumMass > InvMass` check) | **V** | `ftf/theo_fs_generator.cuh`. The retry loop is the model and not a safety net: each attempt REBUILDS BOTH NUCLEI, so one `apply_yourself` call's deviate count is not a function of the physics alone. It is also a CONDITIONING and not a filter on failures - the unphysical-residual table rejects the attempts with the most hit nucleons, 7.2% of them for C12 on carbon and 1.6% for a proton, which moves every distribution measured through it (docs/RISK.md V105). `ftf_prescatter.csv` measures the model with the loop taken off and that table's own four-way outcome: 18,569/673/711/47 against Geant4's 18,573/675/697/55 out of 20,000. After 1000 attempts Geant4 returns the primary unchanged at `z = 2*OuterRadius` - an elastic-looking final state out of an inelastic process - and `kScatterAttemptsExhausted` says so |
| **G4TheoFSGenerator::ApplyYourself** | **P** | same file, entry point `ftf::apply_yourself()`. The two dummy branches below 100 MeV (a charm/bottom hadron, a hypernucleus) are reproduced rather than refused, because returning the primary IS what Geant4 does. **All three hand-overs are wired**: `Propagate` for a hadron beam, `PropagateNuclNucl` for an ion one since P11c - with `MakeCoalescence` in front of it, both residuals emitted, and the projectile's boosted back to the lab from the rest frame `propagate_nucl_nucl_residuals` leaves it in - and, since P11d part 2, `G4DecayStrongResonances` for the event that hit EVERY target nucleon, which on hydrogen is the only path there is. **Refused by name:** `G4QuasiElasticChannel` and `G4CRCoalescence`, both unreachable in QBBC |
| **G4FTFAnnihilation** (`Annihilate`, `Create3QuarkAntiQuarkStrings`, `Create1DiquarkAntiDiquarkString`, `Create2QuarkAntiQuarkStrings`, `Create1QuarkAntiQuarkString`, `UnpackBaryon`, `GaussianPt`) | **V** | `ftf/annihilation.cuh`. All four channels and the nine-by-two weight table that picks among them. Nine collisions x 8 phases - both PDG codes, both four-momenta, statuses, collision counts, the projectile's time and position, both partons AND their momenta, the additional string with its own two partons, and the draw count: **2,862 comparisons, worst 0**, reaching all four channels. `GetProbabilityOfAnnihilation()` is non-zero only for an anti-baryon projectile, so no other beam reaches this at all. It is also the only producer of `theAdditionalString`, which is what makes `CreateStrings`' `HadronIsString` arm reachable - and that arm rebuilds the string from the parton objects as they are, so `SplitableHadron` has to store the parton momenta that nothing else in FTF reads back |

| **The entry CONTRACT** - `ftf/ftf_entry.cuh`, added by P11d | **V** | The one header a caller outside this package includes. It exposes a sized workspace type, a `Handle` a kernel thread takes one slot of, a host builder that allocates and uploads, and `apply` - and **nothing of the model**. It exists because P12 reported 200,000 at-rest captures refused with "no workspace builder outside its own model tests": the entry point was validated and unreachable. `tests/test_ftf_entry.cu` proves it from outside, including only this header. docs/RISK.md V145 |
| the workspace **sizing**, and its unit | **V** | The workspace lives for ONE `apply_yourself` call, so a run needs one per thread INSIDE it - not per track in the pool, not per event. `entry::Workspace` (ion beams, `kMaxProjA = 64`) is **539,096 B**; `entry::HadronWorkspace` (`kMaxProjA = 1`, for P12 and P13) is **458,088 B**; `LundTables<double>` is 9,648 B and shared once for the run. Both shrank by 8 B when P9e's V180 removed the Gaussian cache from `bic::Nucleus3DScratch`, which the workspace embeds once, and V167's `static_assert`s refused the build until these numbers moved with the types - their first catch. 64 slots is 32.91 MB, 256 is 131.63 MB, 1,024 is 526.48 MB, and the per-TRACK reading of a 65,536-track batch would be **33.7 GB** - past every card this project targets, which is why the contract makes the caller state `n_slots` and refuses a thread past the end (`kNoWorkspaceSlot`) instead of aliasing two threads onto one workspace. A 1 GB budget buys **1,991** `Workspace` slots or **2,343** `HadronWorkspace` ones. BOTH GREW TWICE IN P11d PART 2, and both times for the decay pass: 22,552 B for `G4DecayKineticTracks`' own list (`bic::DecayTrack` is 88 B and is not a prefix of `preco::CascadeTrack`), then 105,728 B more when `kMaxTracks` went 256 -> 512, which bounds five arrays and `StringsWorkspace`'s `kMaxOut` at once. The second rise bought the heavy-ion tail: `list_full` went from 323 of 36,000 ion events to 66, and those 66 are all at ONE of the 72 points, Fe56 on Pb207 at 20 GeV per nucleon (13.2% of its 500 events) - the corner of the grid. Every other beam, target and energy is clean **P24 (docs/RISK.md V236):** `entry::Workspace` is **671,256 B** (`kIonMaxTracks` = 832, read off QBBC's own FTFP at Fe56 on Pb207 at 20 GeV per nucleon: at most 663 tracks after the decay pass in 2,000 events); a 1 GB budget buys 1,599 slots; `HadronWorkspace` unchanged at 458,088 B. **V970:** `Workspace` **677,936 B**, 1,583 slots a GB; `HadronWorkspace` 462,208 B |
| the sizing table as a **compile-time** fact (P11f) | **V** | `entry::kWorkspaceBytes`, `kHadronWorkspaceBytes` and `kLundTableBytes` are `constexpr sizeof`, with `static_assert`s pinning all three and a fourth asserting that `HadronWorkspace` is the smaller type. The table used to be prose and it drifted 24% - it said `HadronWorkspace` was 266,344 B where `sizeof` gave 329,816, so a caller sizing 1,024 slots budgeted 272.8 MB and needed 337.7 MB (docs/RISK.md V167, found by P12b). A change to any array in `FtfWorkspace` now fails the build with a message naming the three places the number lives. Measured that it bites: one byte off the asserted value fails the compile and nothing else does |
| an **ion over the workspace's capacity**, refused by name in ONE attempt (P11f) | **V** | `entry::HadronWorkspace` has `kMaxProjA = 1`, so every ion is over it, and the header has always promised "refused by capacity, with `refused_a` naming the mass number". It did not happen: `ftf_scatter`'s retry guard tested two of `FtfModelReport::any()`'s eight terms and `involved_capacity` was not one, so an unchangeable refusal span all 1,000 attempts and came back `kPrimaryUnchanged` with no name. P12b's timing is the proof - 0.50 ms a call, **flat in Z**, because the capacity test returns before both `nucleus_init` calls, so 1,002 attempts built nothing. The guard is `report.any()` now, which is safe because `ftf_model_init` (ftf_model.cuh:1483-1619) sets only `refused`, `involved_capacity` and `nucleus_failed` - every retryable flag belongs to `ftf_get_strings`, whose guard is deliberately left alone. `entry::Report` gained `capacity_a` because the mass number had nowhere to go. Measured over deuteron, triton, He3 and alpha at 10 GeV on carbon, 50 events each: **0 -> 50 of 50 refused by capacity with the right mass number, 50 -> 0 primary-unchanged, 1002 -> 1 attempt**, with a proton through the same workspace running 200 of 200. docs/RISK.md V168 |
| **`apply` REPLACES the final state, it does not append** | **V** | Stated in the contract header because P12b found it the hard way: `apply_yourself` opens with `out.clear()`, which wiped the EM cascade's gammas `G4HadronicAbsorptionFritiof` had already appended. That is what `G4HadronicInteraction::ApplyYourself` is entitled to assume - Geant4 constructs a fresh `G4HadFinalState` per model call - and a reused workspace makes a stale list the likelier bug, so the behaviour stands and the contract says so. A caller with secondaries of its own keeps them in a local list and re-appends, which is what the Bertini arm already does |
| **G4DecayStrongResonances::Propagate** and **G4DecayKineticTracks** over the string products (P11d part 2) | **V** | `ftf/theo_fs_generator.cuh`'s `ftf_decay_kinetic_tracks`, over P9d's contract header `bic/kinetic_decay.cuh`. It is the FIRST line of all three arms in 11.1.1 - G4GeneratorPrecompoundInterface.cc:148 and :484, and the opening statement of `G4DecayStrongResonances::Propagate` - so it runs once before the arms divide, which is also the only placement that keeps the deviate order: every `G4UniformRand` in that file is at :191 or :538-571, all after the pass. What remains of `G4DecayStrongResonances` after the decay is a copy into `G4ReactionProduct`s with `SetMass(PDGMass)`/`SetTotalEnergy(t())`/`SetMomentum(vect())` - the same three fields the precompound interface fills - so one emitter serves both. **This is what unblocked the package:** the 96-point generality sweep went from 44 ran / 52 refused to **96 ran / 0 refused**, the ion arm from 7,081 of 36,000 (19.7%) to **35,932 (99.81%)**, the sub-GeV anti-nucleon arm from 24,366 (67.7%) to **36,000 (100%)**, and `tests/test_ftf_entry.cu` from 7,563 ran / 12,437 refused to **20,000 ran / 0 refused** - with baryon number and charge exact in every one. Secondaries per ion event went 14 -> 35.93 (docs/RISK.md V160). **Refused by name**, three things the engine does not itself check: `kDecayEngineUnknownSpecies`, a track Geant4 would decay whose code the table lacks - enumerated rather than sampled, it is exactly `-3314` and `-3324`, and they fire in 2 of 36,000 ion events (V159); `kDecayEngineRefused`, the engine's own flags MINUS `unknown_species`, which is benign and would otherwise refuse every eta' (V158) - 66 of 36,000 after `kMaxTracks` was raised to 512, every one of them `list_full` and every one at Fe56 on Pb207 at 20 GeV per nucleon; and `kDecayLeftShortLived`, the post-pass re-test, for the two ways Geant4 leaves a resonance undecayed without setting anything a caller can read. The ion arm runs **35,932 of 36,000 (99.81%)** **P24:** with 832 tracks the ion grid runs **36,000 of 36,000**, `list_full` 0, and the ion final state is `entry::kMaxSecondaries` = 856 (Geant4's largest there 680) - docs/RISK.md V236, which also records that the port's ion arm leaves 25-39% fewer secondaries than QBBC's at the five heaviest points *(P29: that was the two residuals handed on undecayed; with P28's de-excitation the mean final state is inside 1 sigma of QBBC's at all five points and the per-species rows agree, docs/RISK.md V272)* |
| **G4GeneratorPrecompoundInterface's `theDeExcitation->DeExcite(anInitialState)`** on FTFP's residuals - `Propagate`'s one and `PropagateNuclNucl`'s two, with the projectile residual's boost back and anti re-typing (P28) | **V** | `ftf/theo_fs_generator.cuh`'s `ftf_deexcite_residual`, over P6's `preco::deexcite`, reached through `ftf::ResidualDeexcitation` handed to `entry::apply` - which `run_one_model<kFtfp>` and the at-rest Fritiof arm both do, with the slot's PreCompound buffers. **Until P28 nothing de-excited an FTFP residual**: the hand-over emitted it whole at `M0 + E*` and FillResult made E* its kinetic energy - 40 MeV per antiproton annihilation at rest, 164 MeV per 1 GeV antiproton interaction in B1, 270 per 10 GeV proton - which was the whole of the B1 sweep's FTFP excess (docs/RISK.md V264-V266). Against QBBC's own instances (`ref/dump/dump_ftfp_tape.cc`, `tests/test_ftfp_tape.cu`: pbar at rest and at 100-1000 MeV, p and pi+ at 10 GeV, on H1, C12, N14, O16, Ca40, 5,000 interactions a side): **1,540 species comparisons, 0 past 5 sigma, worst 3.29** (464 past 5 sigma with the residual emitted whole). `anti_residual_unbound` is unreachable from the transport (`test_anti_handover`'s second pass: 18,000 of 18,000 ran, books balanced). **Refused by name:** a PreCompound or handler refusal on the residual (`GeneratorRefusal::deexcitation`) - none on any campaign. **Not wired:** P12's own `stopping::fritiof_at_rest` (`HadronWorkspace`, used by `tests/test_stopping.cu` only) still hands FTFP no de-excitation; the transport calls `fritiof_at_rest_wide` *(P29: the ion arm, `PropagateNuclNucl`'s two residuals, measured against QBBC's own GenericIon FTFP at the five heavy points of the ion grid - `ref/dump/dump_ion_arm.cc`, `tests/test_ion_arm.cu`, 2,000 and 500 events a point: 171 per-event multiplicity and kinetic-energy comparisons of sixteen species groups, 0 past 5 sigma, worst 2.63; 87 past 5 sigma with the residuals emitted whole. docs/RISK.md V272)* |

**The energy windows, read from the CONSTRUCTED processes and not from the builders.**
`ref/oracle/ftf_windows.csv` walks every hadronic process QBBC registered and writes one row per
model it holds, with the energy range that model is asked for - so the paragraph below is a
measurement rather than a reading of the source, and `test_ftf_model.cu` runs `apply_yourself`
at three energies inside every FTFP row, on carbon and on lead, and reports for each point
whether it ran, refused by name, or did neither (which would fail).
`G4HadronInelasticQBBC::ConstructProcess` gives FTFP the range above
`G4HadronicParameters::GetMinEnergyTransitionFTF_Cascade()` = 3 GeV for p, n, pi+- and, through
`G4HadronicBuilder::BuildKaonsFTFP_BERT`, for K+-; `BuildFTFP_BERT(..., bert=false)` gives it
**all** energies for anti-nucleons, anti-light-ions and anti-hyperons, which is the only way the
sub-GeV arm is reachable and therefore the only reason `AdjustNucleons` matters;
`G4IonPhysicsXS` gives it 3 GeV/nucleon and above for d, t, He3, alpha and GenericIon, on the
same process as `G4BinaryLightIonReaction` below 6 GeV/nucleon. The quasi-elastic channel is
absent because no QBBC builder calls `SetQuasiElasticChannel`.

The table adds three things reading the builders did not give. **The LAMBDA gets FTFP too**, on
`lambdaInelastic` from 3 GeV, and the **anti-lambda at every energy** - a hyperon beam is not
something this document mentioned, and it is the one FTFP row this package cannot run, because
P5's `G4HadronNucleonXsc` has no lambda branch and reports `kHadronNucleonXscRefused`. **The
NEUTRON has no FTFP row at all**: QBBC gives it `NeutronGeneralProc`, whose
`GetHadronicInteractionList()` is empty because the models live inside the sub-processes it
wraps - so a neutron reaches FTFP through a door this table cannot see, and P8d's note about
`EnableNeutronGeneralProcess` applies here too. And every ceiling is **100 TeV**, not the 50 GeV
the statistical cases stop at; the sweep caps itself at 100 GeV.

**What that means for what is usable today.** p, n, pi+- and K+- above 3 GeV go all the way from
`apply_yourself` to the hand-over. An **ANTI-NUCLEON above 1 GeV/c** does too: its annihilations
are written, 20,000 anti-protons and 20,000 anti-neutrons on carbon and on lead all produce
strings, and 0.24 to 0.30 additional strings per event come out of the three-string channel.
An **ANTI-NUCLEUS** - the anti-deuteron, anti-triton, anti-He3 and anti-alpha QBBC's FTFP list
constructs - builds its nucleus, its participants and its strings (300 of 300 events on carbon
and on lead at 1 and 5 GeV/nucleon, 4.7 to 26.0 strings each) and stops at P6's
`GeneratorRefusal::anti_nucleus` at the hand-over, which the P11c brief leaves refused.
**Below 1 GeV/c it runs too**, since P11c: `AdjustNucleons` and the low-energy arm of
`GetResiduals` are written, and over {pbar, nbar} x {H, C, O, Al, Fe, Pb} x {1, 10, 50, 100,
200, 400} MeV, 500 events each, 24,366 of 36,000 produce a final state with baryon number and
charge exactly right and none refused at `AdjustNucleons`. An ION beam builds its projectile nucleus,
its participants and its strings - the nucleus-nucleus arms of `GetList`, `ReggeonCascade`,
`PutOnMassShell` and `BuildStrings` are written and take the same code as the hadron arms - and
since P11c it goes through the hand-over too, on `PropagateNuclNucl`. Every ion case agrees
statistically once the port is measured the way the oracle was: docs/RISK.md V105.

**And one gap that is not this package's but is on its main path.** 2.1.4 refuses
`G4DecayKineticTracks`, the first line of both `Propagate` entry points, which decays every
short-lived track through `G4KineticTrack::Decay()`. It is written there as an edge case. It is
not: the FTF fragmentation resamples every short-lived product's mass and hands the rho, omega,
K* and Delta on undecayed, so **essentially every FTFP event contains one** and
`preco::propagate_residual` refuses it. Everything above the hand-over is validated; the
hand-over itself is reached and reports. docs/RISK.md V100.

Tests: `test_ftf_model.cu`, **30,501 comparisons**. **Exact, worst 0.000e+00 in all 33 buckets**
(12,365 comparisons) under the eight-value cycle engine. **Statistical**, 24 cases x 20,000
events - {p, n, pi+, pi-, K+} on {C, O, Al, Fe, Pb} at 4, 10 and 50 GeV, {alpha, C12} on {C, Pb}
at 8 and 20 GeV/nucleon, and {pbar, nbar} on {C, Pb} at 5 GeV - thirteen histograms against a
5-sigma gate; plus the rapidity/xF and pT spectra as their first moments per species (`<E>`,
`<pz>`, `<pt2>` in the lab) and the energy balance as `<E_total>` per event, one number per case.
Every one of the 23 statistical rows is under 5 sigma, worst **4.13** (`p_O_10` multiplicity),
and 30,501 comparisons in all, in **156 s**.

`test_ftf_entry.cu`, **34 s**, includes `ftf/ftf_entry.cuh` and nothing else of this package -
if the contract is incomplete it does not compile. {proton, pi+, alpha, anti-proton} x {C, Pb} x
{1 MeV, 10 GeV}: **7,563 events produced a final state with baryon number and charge exactly
right, 300 took the 1000-attempt fallback, 12,437 refused by name, and none was silent or
short of a workspace slot.** Worst mean energy imbalance **1.882 MeV** against a 10 MeV gate
(V115 is why it is a gate and not a law). Four of the sixteen rows are outside FTFP's window and
run 50 events rather than 2,000 because they cost 185-242 ms a call on lead and cannot succeed;
the measurement is in the file header. It also asserts the contract itself: a thread past
`n_slots` is refused rather than served, and a default-constructed handle is not usable.

**The generality sweep.** `ftf_windows.csv` has 17 FTFP rows; the test runs `apply_yourself` at
three energies inside each, on carbon and on lead - 96 (beam, energy, target) points. **44 ran
to a final state, 52 refused BY NAME, none was silent** (it was 11 and 85 before P11c). **All 52
are the same refusal**: `preco::GeneratorRefusal::short_lived_track`, P6's `G4DecayKineticTracks`,
and V100 says why every FTFP event reaches it. `kPropagateNuclNucl`, `kAdjustNucleons` and
`kHadronNucleonXscRefused` have all left the sweep - the ion arm, the sub-GeV arm and the hyperon
cross section are wired - so one gap in one other package is now the whole of what stops FTFP.

*(P23b: the windows walk now also covers K0L and K0S (3 GeV - 100 TeV), sigma+, sigma-, xi0, xi-,
omega- (3 GeV - 100 TeV) and the five other anti-hyperons (every energy), APPENDED after the
original rows - 31 FTFP rows and **180 points: 180 ran, 0 refused, 0 silent**. And the statistical
half gained eight cases at 20,000 events - lambda and K0L and K0S at 10 GeV, anti-lambda at 5 GeV,
each on C and Pb - with G4FTFParameters compared exactly for each (the "model FTF parameters"
bucket, 448 values at 0.000e+00) and every one of the thirteen histograms under the 5-sigma gate:
worst 4.18, k0s_Pb_10's string count, which V88's rule re-ran at 200,000 events on both sides,
where it fell under the 2.54 that is the worst 200k string-count row. The b/c hadrons have FTFP
rows too (`strange_scope.csv`) and are not in the sweep: their projectile arm is not P23b's.
32,566 comparisons in all. docs/RISK.md V226.)*

**The ion arm's own grid.** {alpha, C12, O16, Fe56} at {3, 8, 20} GeV per nucleon on {H, C, O,
Al, Fe, Pb} - the P11c brief's grid, and between them the beams and the targets a
galactic-cosmic-ray transport problem is made of - 72 points x 500 events. **7,081 events
produce a final state, 8.52 secondaries each, 4,634 of them carrying BOTH residuals, and baryon
number and charge are exactly right on every one.** That assertion needs no oracle row:
`G4GeneratorPrecompoundInterface` checks the same two sums in its own debug block. The other
28,919 are `short_lived_track`.

Three of the thirteen exist to LOCALISE a disagreement rather than to find one: the impact
parameter is the geometry alone, `participants` is `A - NumberOfTargetSpectatorNucleons` (the
Glauber count, separately from the reggeon cascade) and `nncoll` is how many of those were
actually excited. The per-object histograms - species, string mass, excited/not-excited - use a
MEASURED variance and not a Poisson one, because a 4 GeV proton on lead makes a dozen strings at
once and the per-event bin count has Var/Mean of 5.7; assuming Var = Mean reported a 1.45%
difference in a quarter-million-count bin as 5.09 sigma.

**V88's rule is applied, and it answered in both directions.** The three hadron cases carrying
the worst z at 20,000 events - n_Fe_10's NN-collision count (3.49), pip_Al_10's multiplicity
(3.43) and pim_C_10's string count (3.31) - are re-run at **200,000 events on both sides**
(`ftf_modelbig_*.csv`). Every one of them FELL: 1.74, 2.42 and 2.54. **C12 on carbon at 8
GeV/nucleon did the opposite**: 5.34 sigma on the participant count at 20,000 became **12.81 at
200,000**, and the NN-collision count 4.92 became 11.05. Growing by about sqrt(10) is what a
real difference does - and the difference was real, but it was not in the physics. It was that
`dump_modelstat` measures the string-level counters from `Init` + `GetStrings` and the port was
measuring them through `ftf_scatter`, whose unphysical-residual table re-samples 7.2% of C12 +
C attempts and 1.6% of proton ones. Both sides run the same two passes now and the row is 2.95.
docs/RISK.md V105. The same rule applied to the C12 NUCLEUS - 200,000 sampled configurations of
its outer radius, transverse RMS and radial RMS against Geant4's (`C12big` in
`ftf_nucstat.csv`) - left it under 3 sigma, which is how the nucleus was ruled out first. That
is the distinction V88 says one 20,000-event number cannot make, and it is worth recording that
it also cannot tell a difference in the model from a difference in what the two sides measured:
growth at sqrt(10) says "real", not "physics".

Device probe, never launched, `-arch=sm_86`: `ftf_apply_device_probe`, which instantiates the
whole of `ftf::apply_yourself`, is **255 registers, a 1,376-byte stack frame and 8/24 bytes
spilled** in the entry function; `ftf_scatter` compiled on its own spills 48 bytes of stores and
104 of loads. 400 bytes cmem[0], 6,008 bytes cmem[2]. The frame grew from 864 bytes in P11d
part 2 and the reason is the decay engine: `ftf_decay_kinetic_tracks` is behind a `__noinline__`,
but `bic::decay_kinetic_tracks` carries a four-slot daughter buffer and `kinetic_decay_one` a
13-slot width array, and those are frames of their own. The
hand-over into P6 is behind a `__noinline__` and costs a 0-byte frame, because it stops at
`propagate_residual` and does not pull in `preco::deexcite`'s 10 kB.
`sizeof(FtfWorkspace<250,64,512,320,512,96>)` is **487,392 bytes** - two nuclei, a 565-slot
splitable-hadron pool (the 64 extra slots are G4FTFAnnihilation's `theAdditionalString`), the
interaction list, 320 excited strings and P11's 74,296-byte string-decay workspace - one per
TRACK in flight and every byte behind a pointer. That is six times P11's and it is the number to
look at before this runs on a device: docs/RISK.md V101.

#### 2.1.12 The Bertini cascade: the whole INUCL tree (P10, P10b)

`G4CascadeInterface` and the INUCL tree under it, as QBBC configures it, end to end: the tables,
`G4NucleiModel` in both halves, `G4LorentzConvertor`, the hadron-hadron collider, the
intra-nuclear cascade with coalescence and the recoil bookkeeping, Bertini's own de-excitation,
and `ApplyYourself` with its retry loops. The entry point is
`bert::apply_yourself(HadProjectile, HadNucleus, HadFinalState, ...)`.

**Four oracles at four levels, and the reason there are four.** Each piece of the tree is
separately constructible in Geant4 and has a public entry point, so each is compared value for
value under a prescribed eight-value engine: the tables and the collider (P10), one cascade step
and one whole cascade (`bertini_initcascad.csv`, `bertini_fate.csv`, `bertini_cascader.csv`,
`bertini_coalescence.csv`), and the five de-excitation entry points (`bertini_deexcite.csv`).
The ASSEMBLY cannot be: `ApplyYourself` runs up to twenty collider attempts, each up to a hundred
cascader attempts, each up to a hundred cascades, and under a prescribed engine every rejection
sampler in that stack exhausts rather than samples (docs/RISK.md V132). So the top level is
compared as a distribution, against `bertini_apply.csv` and `bertini_apply_species.csv`, and the
exactness lives one level down where it can.

**QBBC contains Bertini three times, in two configurations.** `G4HadronInelasticQBBC` builds one
instance for p and n over 1-6 GeV and one for pi+ and pi- over 1-12 GeV, and calls
`usePreCompoundDeexcitation()` on both, so those four species de-excite through P6's `preco::`
module. `G4HadronicBuilder::BuildFTFP_BERT` builds a third for K+, K-, K0S, K0L and the six
hyperons over 0-6 GeV and does not, so those run the cascade's own evaporators.
`bertini/cascade_params.cuh` carries all three windows and both de-excitation choices, read from
`ref/oracle/bertini_params.csv` rather than from `G4CascadeParameters`' defaults. docs/RISK.md
V118. The three windows as `qbbc_bertini_range` answers them, each verified against the dump and
pinned in `tests/test_bertini_apply.cu`:

*(P13: it is SIX times, in two configurations. `G4EmExtraPhysics` builds three more - one in
`ConstructGammaElectroNuclear` for the photon over 199 - 6000 MeV, and one inside each of
`G4ElectroVDNuclearModel` and `G4MuonVDNuclearModel` for the equivalent photon below 10 GeV -
and all three are plain `new G4CascadeInterface`, so all three keep `useCascadeDeexcitation()`.
The same residual therefore de-excites through `bertini/deexcite.cuh` when a photon made it and
through P6 when a proton did. `qbbc_bertini_range` is not extended, because the photon's window
is P13's configuration and not this package's: `emextra::qbbc_config(22)` and
`emextra::qbbc_gamma_deexcite_choice()` carry it. docs/RISK.md V170.)*

| species | window | de-excitation | applicable to the model? |
|---|---|---|---|
| p, n | 1,000 - 6,000 MeV | PreCompound (P6) | yes |
| pi+, pi- | 1,000 - 12,000 MeV | PreCompound (P6) | yes |
| K+, K- | 0 - 6,000 MeV | the cascade's own | yes |
| K0S, K0L | 0 - 6,000 MeV | the cascade's own | **yes, by a coin** - docs/RISK.md V227 (V139 said NO and was wrong) |
| lambda, sigma+/-, xi0/-, omega- | 0 - 6,000 MeV | the cascade's own | yes |
| everything else, incl. sigma0, anti-nucleons, anti-hyperons, light anti-nuclei, photons, muons | - | - | no window at all |

Two rows there are not what the builder alone would say. **K0S and K0L have a window and no model
behind it**: `G4InuclElementaryParticle::type` names `G4KaonZero` and `G4AntiKaonZero` and not the
weak eigenstates, so `IsApplicable` refuses both and every K0S or K0L handed to Bertini is
`NoInteraction` - V139. *(P23b: NOT SO. The function's last statement mixes a K0S or a K0L back to
kaonZero or kaonZeroBar with `G4UniformRand() > 0.5`, so both are applicable - Geant4's own
instance says 1 for both in `strange_scope.csv` - and an interaction costs two deviates before the
cascade, IsApplicable's and createBullet's. The port spends both and runs them; V227. And the
hyperon row named the sigma0 and should not have: it is not in `sHyperons`, QBBC gives it no
inelastic process at all, and `qbbc_bertini_range(3212)` has always said so.)* And **a muon has
no window but IS applicable**, because
`G4CascadeMuMinusPChannel` exists; what keeps it out is that QBBC registers no Bertini process on
one. "The physics list offers it" and "the model accepts it" are written in different packages and
nothing in Geant4 compares them, so both are evaluated together in the test rather than read.

**Why the exact half is exact.** Geant4 lets a random engine be installed, so
`ref/dump/dump_bertini.cc` drives the samplers under an eight-value uniform cycle and dumps the
number of deviates each call consumed beside its answer. One sampler cannot be driven that way -
`BetaKopylov` is an unbounded rejection loop taking two deviates per trial, so a period-8 cycle
gives it four distinct trials and none is ever accepted - and the phase-space pass therefore uses
a 64-bit LCG written out in integer arithmetic on both sides. Both engines are reproduced exactly
in `tests/test_bertini_collide.cu`.

| Geant4 class | QBBC | | Where |
|---|:--:|:--:|---|
| **G4CascadeParameters** (+ the three instances QBBC builds, and their energy windows) | yes | **V** | `bertini/cascade_params.cuh`; all 20 parameters and three windows at 17 digits, exact. `doCoalescence` defaults TRUE and four of the radius/scale parameters come from `G4HadronicDeveloperParameters` and not from the initialiser - see docs/RISK.md V118 |
| G4InuclElementaryParticle, G4InuclParticleNames, G4InuclSpecialFunctions | yes | **V** | `bertini/inucl_particle.cuh`; mass, charge, strangeness, baryon number and nine predicates for 43 type codes, plus `inucl_store_momentum` - G4InuclParticle keeps a direction, a kinetic energy and a mass, NOT a four-vector, and the round trip through it is what makes a photon-nucleon collision agree at 2.5e-14 instead of 2e-7 (docs/RISK.md V125) - plus `randomInuclPowers`, `randomCOS_SIN`, `randomPHI`, `G4cbrt` (BOTH overloads - the integer one is `G4Pow::Z13`, the double one is exp/log, and `generateModel` calls both), `nucleiLevelDensity`, `paraMaker`. `G4Pow::powN(0, n)` is 0 for every n including 0, so the INUCL power series collapse at zero kinetic energy - docs/RISK.md V120. *(P23b: `type(const G4ParticleDefinition*)`'s last arm - a K0S or K0L becomes kaonZero or kaonZeroBar on `G4UniformRand() > 0.5` - is `inucl_type_from_pdg_draw`, one deviate for those two codes and none for any other, exact with its draw count against `strange_k0type.csv`; the pure `inucl_type_from_pdg` still answers 0 for them, as a map without a deviate must. docs/RISK.md V227)* |
| **G4CascadeChannelTables** and the 34 `G4Cascade*Channel` data classes, G4CascadeFunctions, G4CascadeSampler, G4CascadeData, G4CascadeInterpolator, G4PionNucSampler / G4KaonSampler / G4KaonHypSampler | yes | **V** | `bertini/channel_tables.cuh` on `src/data/bertini_channels.hh`, generated by `tools/extract_bertini_channels.pl` (counts asserted against the template arguments): 185,970 cross sections, 42,890 final-state codes, 9,472 derived values. 858,362 comparisons, worst 0, **bitwise**. `findFinalStateIndex` returns an absolute index on one path and a relative one on the other, and `G4CascadeMuMinusPChannel` reads off the end because of it - refused by name, docs/RISK.md V119 |
| G4TwoBodyAngularDist and its 15 distributions, G4MultiBodyMomentumDist and its 4, G4InuclParamAngDst, G4InuclParamMomDst, G4VThreeBodyAngDst | yes | **V** | `bertini/angular_dist.cuh` on `src/data/bertini_angdst.hh` (2,541 values); every `ChooseDist` verdict and every `GetCosTheta`/`GetMomentum` under the cycle with its draw count, worst 0 |
| **G4NucleiModel** - `initializeCascad` (both), `choosePointAlongTraj`, `generateNucleon`, `generateInteractionPartners`, `generateParticleFate` | yes | **V** | `bertini/cascade_model.cuh`, on P10's zone tables. 565,916 comparisons - 1,056 entry points and 18,432 cascade steps against `bertini_initcascad.csv` and `bertini_fate.csv` - with draw counts, multiplicities, product types, positions, zones, paths, reflection counters, generations and the nucleon census all **exact** and four-momenta worst 8.4e-15. The grid runs a momentum of ZERO and a radially incident photon because each reaches an expression nothing else does (docs/RISK.md V127). `resetReflection` clears the flag and not the counter - V126 - and no one-step grid can see it, so it is asserted directly. The NUCLEUS-projectile `initializeCascad` is transcribed (A < 5, the only case it handles) but QBBC never gives Bertini an ion, so it has no oracle row and is marked `P` below |
| **G4NucleiModel** - `generateModel` and everything deterministic under it | yes | **V** | `bertini/nuclei_model.cuh`; 6,687 comparisons over 13 nuclei - zone radii and volumes, both adaptive density integrals, nucleon densities, Fermi momenta and kinetic energies, the five-slot potential fold over all 44 type codes, binding-energy differences, `getZone`, `useQuasiDeuteron`'s whole truth table, `totalCrossSection` and `absorptionCrossSection` - worst 0 with **tolerance 0** in all 45 buckets. `passTrailing` cannot reject anything with the dumped `radiusTrailing` of 0, and both halves of that are pinned |
| G4LorentzConvertor | yes | **V** | `bertini/lorentz_convertor.cuh`; no oracle of its own - it is measured through the collider, whose 24,716 final-state four-momenta go through `toTheCenterOfMass`, `rotate`, `rotate(v1,v2)` and `backToTheLab`. `scm_momentum` means the reversed target momentum after one call and the bullet momentum after the other, and `rotate` uses it as the reference axis either way, so the two are separate functions here |
| **G4ElementaryParticleCollider** (`collide`, `generateMultiplicity`, `generateOutgoingPartTypes`, `generateSCMfinalState`, `fillOutgoingMasses`, `generateSCMpionAbsorption`, `generateSCMpionNAbsorption`, `pionNucleonAbsorption`) | yes | **P** | `bertini/ep_collider.cuh`, entry `bert::ep_collide()`. 10,752 cases - 28 particle pairs x 12 lab momenta x 2 target states x 8 phases x 2 generator settings: draw counts, multiplicities, product types and refusals **exact**, four-momenta worst 2.5e-14. The target is run at rest AND with a Fermi momentum, because a head-on collision makes `G4LorentzConvertor::rotate` the identity and the first grid never applied it - docs/RISK.md V124. **Refused by name:** `generateSCMmuonAbsorption` (P12's muon capture), and `generateSCMpionNAbsorption` from this entry point because it needs a residual-nucleus mass the collider is given by `setNucleusState` - the routine itself is transcribed and takes that mass as an argument. Both refusals are exercised, the second by turning `piNAbsorption` on |
| G4CascadeFinalStateAlgorithm, G4CascadeFinalStateGenerator, G4HadDecayGenerator, G4VHadDecayAlgorithm | yes | **V** | same file. `IsDecayAllowed` is the only thing that stops a final state heavier than the collision, and it is two base classes up in `hadronic/util` - docs/RISK.md V122. A final state generated on the tenth attempt is DISCARDED by `generateSCMfinalState`'s exit test; no oracle case succeeds on its tenth pass, so the grid cannot see the off-by-one and `fs_retry_exhausted` is asserted directly instead - docs/RISK.md V121. `FillUsingKopylov` is off by default and is measured anyway, through a second oracle pass with `/process/had/cascade/usePhaseSpace true` |
| **G4IntraNucleiCascader** (`collide`, `initialize`, `newCascade`, `setupCascade`, `generateCascade`, `finishCascade`, `finalize`, `processTrappedParticle`, `particleCanInteract`), **G4CascadParticle**, **G4CollisionOutput**, **G4InuclNuclei**, **G4CascadeCheckBalance**, **G4CascadeRecoilMaker**, **G4CascadeCoalescence** | yes | **P** | `bertini/intra_cascader.cuh` and `bertini/collision_output.cuh`. 861,952 comparisons against four oracle files, of which 576 whole events (`bertini_cascader.csv`) and twelve hand-built coalescence states: draw counts, multiplicities, product types, the residual's (A, Z) and excitation all **exact**, four-momenta worst 8.4e-15 per step and 1.4e-10 for a whole Pb cascade (one particle in the longest of 576 events - see the tolerance note in the test). The nuclei are 4, 9, 12, 27, 56 and 207 because G4NucleiModel has three density shapes and the first two are the only way to reach two of them; He-4 is also what found the bare-recoil-nucleon store and the three meanings of `small_ekin` - docs/RISK.md V129. `minimum_recoil_A` is dead code in 11.1.1 - V130. **`decayTrappedParticle` is ported (P10c)** onto P4's decay module, through the seven hyperon tables section 3 records: a hyperon trapped below the potential is decayed where it stands and the daughters go back on the cascade stack. Geant4's boost of those daughters is a no-op because a Bertini-GeV energy is passed to a Geant4-MeV parameter, and the port evaluates the same guard rather than assuming the answer, refusing by name above the 1,115.68 GeV where it would stop being a no-op - docs/RISK.md V136. Wiring it is also what exposed a wrong `okay()` that the refusal had masked - V137. **Refused by name:** `rescatter`/`preloadCascade`/`processSecondary`/`releaseSecondary` (the `Propagate` entry, P11's), and every buffer capacity. `G4CascadeHistory` changes no result and is not ported (`showHistory` is 0) |
| **G4CascadeDeexcitation**, **G4NonEquilibriumEvaporator**, **G4EquilibriumEvaporator**, **G4Fissioner** (+ G4FissionStore, G4FissionConfiguration), **G4BigBanger**, **G4CascadeDeexciteBase** | yes | **V** | `bertini/deexcite.cuh`. 19,822 comparisons against `bertini_deexcite.csv` - 15 fragments x 4 exciton configurations x 5 entry points x 8 phases, each entry point dumped on its own because each is separately constructible in Geant4. Draw counts, multiplicities, product types and the residual's (A, Z) **exact**; four-momenta worst 2.2e-13, excitations 6.0e-13. Reached by the kaon/hyperon instance; p, n, pi+ and pi- de-excite through P6 (docs/RISK.md V118) and both arms are wired. **`Z*Z/A` in the fission width is INTEGER division** and it moves lead from the tabulated barrier to the liquid-drop one - a factor of 22 in the fission width and a different channel - docs/RISK.md V131. `explosion()` is two different functions with the same name, one on the base class and one on the evaporator, and they disagree in both directions. The equilibrium evaporator's recursion into its own fission fragments is flattened onto a workspace stack, depth 3 by the fission threshold. **Refused by name:** `G4FissionStore::generateConfiguration`'s off-the-end read, a big bang with more nucleons than the workspace holds, and every capacity. `G4BigBanger`'s own "No bang! Don't know why" exhaustion is Geant4's outcome, not a refusal, and is reproduced |
| **G4CascadeInterface** (`ApplyYourself`, `IsApplicable`, `createBullet`, `createTarget`, `copyOutputToHadronicResult`, `makeDynamicParticle`, `checkFinalResult`, `retryInelasticProton`/`Nucleus`, `coulombBarrierViolation`, `NoInteraction`), **G4InuclCollider** (`collide`, `deexcite`, both de-excitation choices), **G4PreCompoundDeexcitation** | yes | **P** | `bertini/cascade_interface.cuh`, entry point `bert::apply_yourself(HadProjectile, HadNucleus, HadFinalState, ...)` with P5's shapes. Compared STATISTICALLY - three nested retry loops mean no prescribed engine survives to the top - against `bertini_apply.csv` and `bertini_apply_species.csv`: **22,531 comparisons over 95 cases and 190,000 events, every asserted bucket inside its band**, worst 3.2 sigma on the multiplicity, 4.5 on one low-count fragment yield, 4.9 on one fragment spectrum and 3.9 on one kaon angle. Energy and z-momentum are compared relatively (they are conservation identities, not random variables - docs/RISK.md V133) and agree to 6e-7; the oracle's momentum-non-conservation column is `mean_pz` minus a constant and is asserted as that identity, which holds to 3.3e-14 and checks the mass table on the way. Both de-excitation arms are wired AND both are in the grid: p, n, pi+, pi- to P6's `preco::deexcite`, K+, K-, lambda to the cascade's own evaporators, selected by `qbbc_bertini_range(pdg)` - docs/RISK.md V118. The kaon and hyperon cases were added after the first grid, which had nucleons and pions only and therefore never ran `bertini/deexcite.cuh` above the level of its own oracle - docs/RISK.md V124, and they are what measured V135 and then V137. **Refused by name:** `G4LightTargetCollider` (a photon on A < 3 - P13's; *P13: WRITTEN, in `emextra/light_target.cuh`, as a SIBLING of this entry point rather than inside it, because `G4CascadeInterface::ApplyYourself` branches to it before `createBullet` - see 2.1.14. This enumerator stays because it is still the only thing that can report a projectile reaching that branch, and nothing under `bertini/` changed*), hyper-nuclear targets, `throwNonConservationFailure` (a kernel cannot throw: `ApplyResult::would_throw` carries it out and the campaign compares the count against the oracle's `thrown` column, both zero over 190,000 events), and every capacity. `Propagate`/`rescatter` is P11's entry and is not ported. **The refusal rate over the whole grid is 11 events in 190,000** - 0.006%, all of them `kFate` from the nuclei model, none above 0.2% in any case. It was 8,095 until P10c decayed the trapped hyperons instead of refusing them (docs/RISK.md V135, V136), and that is the difference between sixteen cases that could only be reported and sixteen that are asserted and pass. *(P23b: K0S and K0L are applicable and RUN - `IsApplicable` and `createBullet` each spend the deviate `G4InuclElementaryParticle::type` draws for them (`interface_is_applicable_draw`, `inucl_type_from_pdg_draw`), the second deciding kaonZero or kaonZeroBar for the call, and `makeDynamicParticle`'s mixing is `interface_mix_neutral_kaon`; both coins exact against `strange_k0type.csv`. The campaign is 140 cases and 280,000 events now - K0L and K0S at 500 and 3,000 MeV and sigma+, sigma-, xi0, xi-, omega- at 1 GeV on C, O, Al, Fe and Pb added - 32,169 comparisons, 0 failures, the new cases' worst 4.08 sigma, 65 refusals in 280,000 events, all kFate. Nothing else this interface accepts and QBBC can hand it is refused: every species QBBC registers a Bertini model on is applicable here (`strange_scope.csv`'s `bertini_applicable` against `interface_is_applicable` for all 65 strange and heavy species), and the at-rest sigma-, xi- and omega- are P12's and run. docs/RISK.md V227)* |
| **G4IntraNucleiCascader::decayTrappedParticle**, and the seven hyperon `G4DecayTable`s it needs | yes | **V** | `bertini/intra_cascader.cuh` on P4's `decay::sample_decay`, through the lambda / sigma+ / sigma0 / sigma- / xi0 / xi- / omega- rows P10c added to `physics/decay/decay_tables.hh` (section 3). Those rows are compared against `ref/oracle/decay_tables.csv` like every other row there - 30 channels, **worst relative deviation 0.000e+00** on parent mass, width, lifetime, branching ratio, two-body Pmx and daughter mass and width - and `ref/dump/dump_decay.cc`'s `kSpecies` grew from eight entries to fifteen so the new species get the same six comparisons the old eight get. All eleven channels are `G4PhaseSpaceDecayChannel` with two daughters, so no sampler came with them. **Measured over the 190,000-event grid: 10,234 trapped decays** - lambda 7,999, sigma0 2,215, sigma+ 11, xi0 4, xi- 4, sigma- 1, omega- 0. The sigma0 is the only hyperon channel that emits a photon, so a trapped one puts a gamma back on the cascade stack, and lambda -> sigma0 -> lambda is a cycle the cascade runs until the nucleus empties; omega- is never trapped in this grid and its table stands on Geant4's authority rather than on measured need. *(P23b: with omega-, xi0, xi-, sigma+ and sigma- projectiles in the grid, 41,476 trapped decays over 280,000 events - xi0 1,128, xi- 778, and the first omega-, 1.)* **Refused by name:** the boost above 1,115.68 GeV, where Geant4's GeV-into-a-MeV-parameter stops being a no-op (`kTrappedHyperonBoost`, docs/RISK.md V136), and a daughter with no `G4InuclParticleNames` code, which Geant4 emits as a null secondary (`kTrappedDaughterNotInucl`); both unreachable for these eleven channels and both evaluated rather than assumed |
| photonuclear and muon-capture entry points, hyper-nuclei | - | **-** | refused by name. `G4CascadeInterface` serves P13 and P12 through the same class, but their callers are not this package's. A **mu- is applicable** - `G4CascadeMuMinusPChannel` exists, so `IsApplicable` says yes - and what keeps it out of a QBBC run is that no Bertini process is registered on a muon at all; `tests/test_bertini_apply.cu` pins both halves, after the first version of the pin asserted the opposite and was corrected against the source rather than the other way round |

Tests: `test_bertini_data.cu` - 865,049 exact comparisons, worst 0 in all 47 buckets;
`test_bertini_collide.cu` - 173,074 comparisons, worst 2.5e-14, everything else exact;
`test_bertini_cascade.cu` - 861,952 comparisons over the cascade half, the whole intra-nuclear
cascader and coalescence, worst 1.4e-10 (one particle of the longest of 576 events; everything
per-step is at 8.4e-15 and every discrete quantity - draw counts, multiplicities, product types,
zones, generations, the nucleon census - is exact); `test_bertini_deex.cu` - 19,822 comparisons,
worst 2.2e-13; `test_bertini_apply.cu` - 22,531 statistical comparisons over 95 cases and 190,000
events, every asserted bucket inside its band, and a species-coverage bucket that walks the PORT's
species rather than the oracle's so that a species Geant4 never made would be visible (16,711
points, none). *(P23b: 140 cases and 280,000 events, 32,169 comparisons, 0 failures - the 95
plus K0L and K0S at 500 and 3,000 MeV and sigma+, sigma-, xi0, xi-, omega- at 1 GeV on the same
five targets, the rest of what QBBC's kaon/hyperon instance is built for; worst new-case deviation
4.08 sigma. Geant4's own K0L and K0S rows are identical to the last digit - Bertini sees only the
coin - and that is asserted; both coins are compared exactly against `strange_k0type.csv`.
docs/RISK.md V227.)* Device probes: `bertini_tables_probe` 68 registers / 288 bytes,
`bertini_nucleus_probe` 60 / 208, `bertini_angdst_probe` 56 / 200, `bertini_collide_probe`
158 / 416, `bertini_fate_probe` 224 / 496, `bertini_deexcite_probe` 214 / 784, all without spills,
and `bertini_apply_probe` - the whole model in one kernel - 255 registers, 11,840-byte stack
frame, 208 bytes of spill stores. 1,811,852 bytes of gmem for the tables. The de-excitation probe
was 6,784 bytes of stack until the big bang's two sort arrays and the fissioner's fifty candidates
moved into the workspace - 6 kB of a thread's frame for two buffers that are the caller's in
Geant4 too. The apply probe's frame is 10,160 bytes of P6's `preco::deexcite` and about 1,700 of
everything else: moving `G4CascadeCoalescence`'s scratch into the workspace took the CASCADE arm
from 6,672 bytes to 1,232 and the combined probe from 11,856 to 11,840, because `ptxas` overlaps
live ranges and the precompound arm is larger - docs/RISK.md V134.

#### 2.1.13 The at-rest processes: what a stopped negative particle does (P12)

`G4StoppingPhysics` and everything under it, as QBBC configures it: which species get which model,
the Fermi-Teller element selection, the atomic cascade down to the K shell, the muon's
capture-versus-decay-in-orbit competition, and the hand-over to a nuclear model. The entry point is
`stopping::at_rest(HadProjectile, MaterialComposition, HadFinalState, ...)` in P5's shapes.

**QBBC's stopping configuration, read from `G4StoppingPhysics::ConstructProcess` rather than
assumed.** `QBBC.cc` does `new G4StoppingPhysics(ver)`, which delegates to the two-argument
constructor and leaves `useMuonMinusCapture` at its default **true**; there is no `useTimeCut` in
this constructor. The gate on every other species is
`GetPDGCharge() <= 0.0 && GetPDGMass() > 130 MeV && !IsShortLived()`, and then:

| species | process | nuclear model | de-excitation |
|---|---|---|---|
| mu- | `G4MuonMinusCapture` | Bertini, **bare** `G4CascadeInterface` | the cascade's own evaporators |
| pi-, K-, Sigma-, Xi-, Omega- | `G4HadronicAbsorptionBertini` | Bertini, `SetMinEnergy(0)` | P6's PreCompound |
| anti-p, anti-n, anti-Lambda, anti-Sigma0, anti-Sigma+, anti-Xi0, anti-nuclei (B < -1) | `G4HadronicAbsorptionFritiof` | FTFP + P6 | P6's PreCompound |
| neutron, proton, pi+, everything else | none | - | - |

Three of the Fritiof species are NEUTRAL, and they pass because the gate is `<= 0.0`; the BASE
class's own `IsApplicable` is `< 0.0` strictly and is consulted only on the Bertini process's
generic path, so a neutral antiparticle is stopped by a process whose base class says it is not
applicable to it. A neutron is neutral, heavy and long-lived and still gets nothing - it matches
neither explicit list and falls to the `else` that prints a warning and adds no process.

**The muon's Bertini is not the others' Bertini, and that is a FOURTH instance in a THIRD
configuration.** `G4HadronicAbsorptionBertini`'s constructor calls `SetMinEnergy(0.)` and
`usePreCompoundDeexcitation()`; `G4MuonMinusCapture`'s does `new G4CascadeInterface()` and nothing
else. So muon capture de-excites with the cascade's own evaporators and the other five with P6,
after the nucleon, pion and kaon/hyperon instances section 2.1.12 describes. The file's change log
says why: "20121002 K. Genser -- Replaced G4MuMinusCapturePrecompound with G4CascadeInterface
(Bertini)". `G4MuMinusCapturePrecompound` is still in the package, is wired to nothing QBBC builds,
and is named here rather than transcribed.

| Geant4 class | QBBC | | Where |
|---|:--:|:--:|---|
| **G4StoppingPhysics** (`ConstructProcess`, the species split, `useMuonMinusCapture`) | yes | **V** | `stopping/stopping_process.cuh`'s `stopping_arm(pdg)` and `stopping_deexcite_choice`; 19 pins in `tests/test_stopping.cu`, worst 0 |
| **G4ElementSelector** (`SelectZandA`) | yes | **V** | `stopping/element_selector.cuh`; the Fermi-Teller Z with the halogen (0.66) and oxygen (0.56) exceptions, 92 comparisons at worst 0 against `stopping_select.csv`, and the CONSEQUENCE measured through the assembly: water captures on oxygen 69.0% of the time where the bare Z-law gives 80.0%. One uniform for the element and one for the isotope, and NEITHER is drawn when there is only one of them. **Refused by name:** `kAbundanceShort`, the isotope loop running off the end when relative abundances sum below the uniform - Geant4 reads `GetIsotope(ni)` past the vector and what it finds there is not defined by the source |
| **G4EmCaptureCascade** (the K-level table, `ApplyYourself`, `AddNewParticle`) | yes | **V** | `stopping/em_capture_cascade.cuh`; 43 elements x 8 phases against `stopping_emcascade.csv` - draw counts, multiplicities and product kinds **exact at 0**, kinetic energies worst 1.4e-15, and the telescoping invariant (the transitions sum to the K-shell energy) at 1.4e-16, which is one ulp. Every captured particle is treated as a MUON - `fMuMass`, and `ApplyYourself` never reads the projectile - so a pionic or kaonic atom gets muonic level energies; that is the class, not the port. The "local energy deposit" is the binding energy RELEASED, is carried by the secondaries, and is never deposited. At most 14 secondaries, which is the loop's exact bound rather than a margin |
| **G4MuonMinusBoundDecay** (`ApplyYourself`, `GetMuonCaptureRate`, `GetMuonDecayRate`, `GetMuonZeff`) | yes | **V** | `stopping/muon_bound_decay.cuh`; 200 (Z, A) pairs against `stopping_murates.csv`, both rates and the effective charge **exact at 0**, and the grid is PAIRED - every Z with a tabulated A and an untabulated one - so the early exit that sends a listed Z with an unlisted A to Goulard-Primakoff is measured rather than read. The decay-rate table has one row and its lookup is commented out in the source, so the formula always runs; the binding energy is subtracted TWICE from the bound Michel electron, once through the boost and once explicitly. Decay-in-orbit fraction measured against the analytic ratio at four Z: 0.9197/0.9227 (C), 0.3912/0.3935 (Al), 0.0925/0.0913 (Fe), 0.0291/0.0280 (Pb) |
| **G4HadronStoppingProcess** (`AtRestGetPhysicalInteractionLength`, `AtRestDoIt`, `IsApplicable`), **G4HadronicAbsorptionBertini**, **G4HadronicAbsorptionFritiof**, **G4MuonMinusCapture** | yes | **P** | `stopping/stopping_process.cuh`, entry `stopping::at_rest`. The at-rest length is ZERO and NotForced, which is why capture pre-empts `G4Decay` every time and why P4's `decay_at_rest_competitor` says what it says - the two now agree and both are pinned. Reported as a distribution: **16 species x 5 materials x 20,000 events** - every species QBBC gives an at-rest process, including all four anti-nuclei. **The Fritiof arm RUNS** (P12b), through P11d's `ftf/ftf_entry.cuh` and nothing else of the model: the caller holds an `entry::Handle<entry::HadronWorkspace>`, a thread takes slot `tid`, and this single-threaded campaign uses **one slot of 329,816 bytes** - measured with `sizeof`, against the 266,344 the entry header's own table states, docs/RISK.md V165 - or 339,464 from `bytes_for(1)` with the Lund table that slots share. Of **1,000,000** Fritiof calls - 10 species x 5 materials x 20,000 - **480,177 (48.02%) produce a real final state**, 5.52 to 5.77 secondaries from the nuclear model depending on species; **400,000 (40.00%)** come back as `kFtfPrimaryUnchanged`, which is EVERY anti-nucleus event and is the undersized-workspace door V166 mislabels; and **119,823 (11.98%)** are refused with a name: `G4DecayStrongResonances` **37,269** (P11d's, landing in parallel on phys/ftf3) and P6's `GeneratorPrecompoundInterface` **82,554**. Against the anti-BARYONS alone - the six species this port can actually finish - 480,177 of 600,000 run, **80.03%**, and the 19.97% that do not split 6.21% strong-resonance decay and 13.76% hand-over. **Refused by name:** `kReentryExhausted` (AtRestDoIt's 100-attempt loop, which Geant4 answers with a FatalException a kernel cannot throw), `kTrappedDaughterNotInucl`, and `kSecondaryOverflow`. Probe `stopping_at_rest_probe`: 255 registers, 13,456-byte stack frame, 284 bytes of spill stores - down from 34,000 when a `HadFinalState` was still a local, docs/RISK.md V144 |
| **G4ElementaryParticleCollider::generateSCMmuonAbsorption** + **G4GDecay3** | yes | **V** | `bertini/ep_collider.cuh`, and it is the one refusal in this port that has been REDEEMED rather than described: P10 refused it by name as P12's, and P12 arrived. Three `mum` pairs in `bertini_epcollide.csv` - diproton, unboundPN, dineutron - compared like every other pair, part of the 189,206 comparisons at worst 2.47e-14. Its own "Illegal absorption" arm is unreachable, because `useQuasiDeuteron(mum, nn)` rejects the pair one level earlier; G4GDecay3's `loopMax` is stored and never used |
| G4MuMinusCapturePrecompound, G4MuonMinusAtomicCapture, G4MuonicAtomDecay, G4HadronicAbsorptionFritiofWithBinaryCascade | n | **-** | in the release; QBBC's `G4StoppingPhysics` constructs none of them. The first was replaced by Bertini in 2012 and its file is still there |

**What the campaign is NOT.** Its multiplicity, deposit and capture-fraction columns are printed
and read, not checked: there is no `stopping_campaign.csv`, because `AtRestDoIt` needs a G4Track in
a G4Material inside a run and the piecewise dumps cannot reach it. So this package differs from the
Bertini one, where `test_bertini_apply` holds its assembly to a dumped oracle over 95 cases inside
five-sigma bands - and an earlier version of `dump_stopping.cc` claimed the two were arranged the
same way. The one assertion that does run through the assembly is `AtomicCascadeSurvives`: a count
that cannot legally decrease. It exists because a plausible wrong number did get through and was
caught by hand off a printed row (docs/RISK.md V164). Closing the gap needs a fourth dump driving
both absorption processes at rest over the same grid with a real engine; it is named in
`dump_stopping.cc` rather than attempted.

Tests: `test_stopping.cu` - **1,089,047 comparisons, 0 failures**, plus the 80-row campaign table.
1,080,164 of those comparisons are `AtomicCascadeSurvives`, one per completed event. The eight
tests this package owns or touches were all rebuilt and re-run for the final report:
`test_bertini_data` 865,049 / 0, `test_bertini_collide` 189,206 / 0, `test_bertini_cascade`
861,952 / 0, `test_bertini_deex` 19,822 / 0, `test_bertini_apply` 22,535 / 0, `test_decay` PASSED,
`test_wiring` PASSED, `test_stopping` 1,089,047 / 0.

**Anti-vacuity, `AtomicCascadeSurvives`.** Run once with its fix removed - the Fritiof arm handed
`fs` straight to `entry::apply` again, which is the bug as it was: the assertion fires on the first
Fritiof species, `anti-p on H2O ... got 6 want 14`, and the run exits non-zero. Nothing else moves:
1,259,476 comparisons, one failing bucket, and every other bucket's worst value identical to the
clean run. The campaign rows show the same impossibility that found the bug by hand - `anti-p C`
reading mean multiplicity 5.750 against mean EM-cascade 10.037, a total smaller than one of its
parts. Fix restored and re-run before commit.

**Where the stepper will call it.** `stopping::at_rest` belongs in `physics/stepper.cuh`'s at-rest
branch beside the decay one, gated as P8b gated hadElastic: a stopped track whose species
`stopping_arm(pdg)` does not answer `kNone` goes here INSTEAD of to `G4Decay`, because the at-rest
length is zero and a zero at-rest length pre-empts. The wiring is P15's and is not done here; the
note is in the entry point's header so the call site is not guessed at.


#### 2.1.14 G4EmExtraPhysics: the photon, electron, positron and muon on a nucleus (P13)

The four processes `G4EmExtraPhysics` builds in QBBC, their three cross sections, and the four
final-state models between the lepton and the engines P3, P6 and P10 already provide. The entry
points are `emextra::photon_nuclear(...)`, `emextra::electron_nuclear(...)` and
`emextra::muon_nuclear(...)`, all in P5's shapes - each one a `G4EnergyRangeManager` plus its
models, which is what a `G4HadronInelasticProcess` IS. The four models underneath them are
`emextra::low_e_gamma_apply`, `light_target_collide`, `electro_vd_apply` and `muon_vd_apply`,
and a caller that reached those directly would be skipping the range manager.

**The configuration is measured, and three documents were wrong about it.** `G4EmExtraPhysics`'
eleven switches are private with no getters, so `ref/dump/dump_emextra.cc` reads the RUNNING
list: every process on gamma, e-, e+, mu- and mu+, from the process manager AND from
`G4HadronicProcessStore` (the gamma's `photonNuclear` is inside `G4GammaGeneralProcess` and is
absent from the manager), every model's `[GetMinEnergy, GetMaxEnergy]`, every data set's name,
and - the column that matters - the high-energy generator inside each `G4TheoFSGenerator`.

| particle | process | cross section | models, in registration order |
|---|---|---|---|
| gamma | `photonNuclear` (inside `GammaGeneralProc`) | `GammaNuclearXS` | `GammaNPreco` 0 - 200, `BertiniCascade` **199** - 6000, `TheoFSGenerator`/**QGS** 3000 - 100000000 |
| e- | `electronNuclear` | `ElectroNuclearXS` | `G4ElectroVDNuclearModel` 0 - 1e9 |
| e+ | `positronNuclear` | `ElectroNuclearXS` | the same OBJECT |
| mu-, mu+ | `muonNuclear` (one process for both) | `KokoulinMuonNuclearXS` | `G4MuonVDNuclearModel` 0 - 1e9 |

Off, and each one asserted by the ABSENCE of its process rather than by reading a flag:
synchrotron (`synActivated`, `synActivatedForAll`), gamma->mumu (`gmumuActivated`), mu->mumu
(`mmumuActivated`), e+->mumu and e+->tautau (`pmumuActivated`), e+->hadrons (`phadActivated`),
all four neutrino processes (`fNuActivated`), and LEND (`gLENDActivated`, which is false and
also unreachable because `ConstructLENDGammaNuclear` is only called in the branch taken when
the gamma general process does NOT exist, and `G4LENDDATA` is unset).

Four corrections to docs/HADRONIC_PLAN.md section 2 and to this document's own 2.2 row:

1. the class is in `physics_lists/constructors/gamma_lepto_nuclear/`, not `electromagnetic/`;
2. **the photon's high-energy generator is QGS**, `G4QGSModel<G4GammaParticipants>` with
   `G4QGSMFragmentation` - not FTFP. docs/RISK.md V169;
3. `GammaNPreco` ends at 200 MeV and Bertini starts at **199**, a deliberate one-MeV seam
   (`cascade->SetMinEnergy(fGNLowEnergyLimit - CLHEP::MeV)`), so a photon there is assigned at
   random with P(Bertini) = (E - 199)/1;
4. QBBC builds Bertini **six** times, not three, and the three this package owns de-excite with
   the CASCADE's own evaporators and not with P6. docs/RISK.md V170.

| Geant4 class | QBBC | | Where |
|---|:--:|:--:|---|
| **G4EmExtraPhysics** (the four processes, their data sets, their models and every window) | y | **V** | `hadronic/emextra/config.cuh`, against `emextra_config.csv`, `emextra_windows.csv`, `emextra_xs.csv` and `emextra_params.csv`: 37 configuration rows, 7 model windows and 4 data-set names exact, 10 off-by-default processes asserted absent, the two transition energies checked against `G4HadronicParameters`, and the model choice counted over 200,000 draws at each of 7 points in the two overlaps against `overlap_probability_upper` - worst 0.00129 |
| **G4PhotoNuclearCrossSection** (GetElementCrossSection, GetIsoCrossSection, ThresholdEnergy, EquLinearFit, GetFunctions) | y | **V** | `hadronic/xs/chips_photonuclear.cuh` on `src/data/chips_photonuclear.hh` (8,281 values by `tools/extract_emextra_chips.pl`, every array's length asserted against the `nL`/`nH`/`nLA`/`nHA` the same source declares). 10,388 element + 530 isotope points, **worst 0 - bit-exact**. The per-Z cache is not ported: `GetFunctions` mixes two table rows with ONE coefficient shared by all 105 (or 224) entries, so the two entries `EquLinearFit` reads are built where they are needed rather than materialising a row to read two of it, and the 0.000e+00 is what says that is identical and not merely equivalent. `GetFunctions`' `else y[q] = 0.` arm is DEAD - hydrogen is the only element with A <= 1.5 and its 144.6821 MeV threshold is above the GDR table's 106 MeV ceiling - and the perturbation that was meant to catch it is what proved it |
| **G4ElectroNuclearCrossSection** (GetElementCrossSection, ThresholdEnergy, GetFunctions, GetEquivalentPhotonEnergy, SolveTheEquation, GetEquivalentPhotonQ2, GetVirtualFactor, HighEnergyJ1/2/3, Fun, DFun) | y | **V** | `hadronic/xs/chips_electronuclear.cuh` on `src/data/chips_electronuclear.hh` (14,112 values). 10,388 element points **bit-exact**, and the three equivalent-photon functions plus their three draw counts over 288 (Z, E, phase) cases under the eight-value cycle, also **bit-exact**. The class is STATEFUL - `GetEquivalentPhotonEnergy()` takes no arguments and reads five members `GetElementCrossSection` left behind - so the state is an explicit `ElnState` and a sampler called on a default one returns zero exactly as Geant4's `lastSig <= 0` guards do. It rounds A to an integer where the photo-nuclear class does not, uses its own seven-digit electron mass and pi, and its `dM` is 3e-6 from the one `G4ElectroVDNuclearModel` uses one line later; all four transcribed as written - docs/RISK.md V172 |
| **G4KokoulinMuonNuclearXS** (ComputeDDMicroscopicCrossSection, ComputeMicroscopicCrossSection, BuildCrossSectionTable, GetElementCrossSection) | y | **V** | `hadronic/xs/kokoulin_muon_xs.cuh`. 540 double-differential points (270 with each of the two arguments its two callers pass - docs/RISK.md V173) and 11,132 element points over 92 elements x 121 energies, worst 7.2e-16. The element cross section is a `G4PhysicsLogVector`, 61 nodes from 1 GeV to 1 PeV, and the transport reads the TABLE: the node rows check the eight-point Gauss-Legendre integration exactly (`ComputeMicroscopicCrossSection` is private and reachable only through it) and the rows between nodes check the interpolation on top |
| **G4GammaNuclearXS** above the data files | y | **V** | `hadronic/xs/particlexs.cuh`, P2's gamma arm finished. The four branches 2.1.1 counted as 1,128 element and 760 isotope refusals are now evaluated: the element straight line to `xs150[Z]`, the element CHIPS value above 150 MeV, the isotope straight line (anchored on CHIPS's ISOTOPE value at 150 MeV, not `xs150[Z]`), and the `coeff[Z][A-amin[Z]]` factor Z <= 2 gets above 10 GeV. Checked against `emextra_gammanuc.csv`: 94 `xs150` values, 92 elements and every isotope the run's elements carry, over a grid that includes 130, 150 and 50000 MeV exactly. `XsRefusal::kPhotoNuclearCrossSection` survives only for Z outside 1..98 |
| **G4LowEGammaNuclearModel** (ApplyYourself) | y | **V** | `hadronic/emextra/low_e_gamma.cuh`, into P6's `preco::deexcite`. The photon is absorbed WHOLE into `G4Fragment(A, Z, p_target + p_gamma)` - the target's own (A, Z), not A+1 - with ZERO excitons, so pre-equilibrium emits nothing and a photo-nuclear reaction below 200 MeV in QBBC is pure evaporation; `n_preco_products == 0` is asserted rather than described. Every secondary is emitted at +1 ns because the model reads `GetTOF()`, which is a sign flag nothing ever sets - docs/RISK.md V171 |
| **G4LightTargetCollider** (collide, GammaDCrossSection, AbsorptionOnDeuteron, SingleNucleonScattering) | y | **V** | `hadronic/emextra/light_target.cuh` - the arm 2.1.12 lists among P10's refusals, written as a SIBLING of `bert::apply_yourself` because `G4CascadeInterface::ApplyYourself` branches to it before `createBullet`; nothing under `bertini/` changed. It matters because two of the three atoms in water are hydrogen and `G4GammaNuclearXS` sends every hydrogen target to CHIPS at every energy. All four reachable arms are asserted with their thresholds bracketed, and all three deuteron channels fire (229/245/26 over 500 draws at 400 MeV). `SingleNucleonScattering` is NOT `G4ElementaryParticleCollider::collide`: the multiplicity is drawn once and walked DOWN, `itry_max` is 200 not 10, and there is no SCM conversion and no sort |
| **G4CascadeInterface** on a photon | y | **V** | `hadronic/emextra/photon_nuclear.cuh` through P10's `bert::apply_yourself`, with `DeexciteChoice::kCascade` - `qbbc_gamma_deexcite_choice()`. `photonuclearOkay` is behind a raw `std::getenv("G4CASCADE_CHECK_PHOTONUCLEAR")` which is unset on this install (`emextra_params.csv` records it, and the test fails if it is ever set), so the filter never runs and is not ported |
| **G4ElectroVDNuclearModel** (ApplyYourself, CalculateEMVertex, CalculateHadronicVertex) | y | **P** | `hadronic/emextra/lepton_vd.cuh`. The equivalent-photon sampling is exact through `emextra_eqphoton.csv`; the three gates, the scattered lepton and the hand-over to the gamma chain are compared statistically. `P` for the >= 10 GeV pi0-into-FTF arm, which is refused by name at the hand-over and is unreachable below a 10 GeV lepton. When it is wired it goes through `ftf/ftf_entry.cuh` and nothing else - P11d's caller-side contract, one 329,816-byte `entry::HadronWorkspace` slot per thread that can have a lepton above 10 GeV in flight, which is not one per lepton and not one overall |
| **G4MuonVDNuclearModel** (ApplyYourself, CalculateEMVertex, CalculateHadronicVertex, MakeSamplingTable) | y | **P** | same file. The 5 x 73 x 800 sampling table is built from `kokoulin::dd_microscopic_xs` term by term, with the `g/mole` factor `MakeSamplingTable` applies and which cancels (docs/RISK.md V173). The `epmax <= CutFixed` return is bracketed at `T = CutFixed + 0.5*m_p - m_mu = 563.478 MeV`, so a 200 MeV muon-nuclear interaction produces NOTHING. `P` for the same FTF arm |
| **G4QGSModel<G4GammaParticipants>** + `G4QGSMFragmentation` + `G4ExcitedStringDecay` | y | **-** | refused by name, `EmExtraRefusal::kQgsGammaString`, over 3 GeV - 100 TeV. P11 ported FTF, which is a different string model. It costs (E - 3000)/3000 of every photo-nuclear interaction in the overlap and all of it above 6 GeV - two thirds at 5 GeV, measured. docs/RISK.md V169 |
| `G4SynchrotronRadiation`, `G4GammaConversionToMuons`, `G4AnnihiToMuPair` (x2), `G4eeToHadrons`, `G4MuonToMuonPairProduction`, the eighteen neutrino classes, `G4LENDorBERTModel` + `G4LENDCombinedCrossSection` | - | **-** | refused by name with the flag value, and each one's ABSENCE from the run asserted |

**What is refused, by name**: the QGS generator above 3 GeV; the two lepton models' FTF arm
above a 10 GeV equivalent photon without a 332 kB workspace; a hyper-nuclear target; the
light-target collider's pion arms (which exist in Geant4 and have no caller in it); a Z outside
1..98 in either CHIPS class; every buffer capacity.

Tests: `test_emextra_config.cu` - the configuration and the two overlaps;
`test_emextra_xs.cu` - 34,995 comparisons, worst 7.2e-16, none refused, and the two CHIPS
classes at exactly 0; `test_emextra_models.cu` - the four models, their thresholds, the three
process entry points and the statistical campaign against `emextra_apply.csv` and
`emextra_apply_species.csv`.

**The campaign.** 126 cases - `G4LowEGammaNuclearModel` at 10, 30, 100, 150 and 199 MeV,
`G4CascadeInterface` at 200, 300, 1000, 3000 and 5000 MeV, `G4ElectroVDNuclearModel` for e- and
e+ at 50, 200, 1000 and 10000 MeV and `G4MuonVDNuclearModel` for mu- at 200, 1000 and
10000 MeV, each on H1, C12, O16, Al27, Fe56 and Pb208 - each driven DIRECTLY, because the model
choice is a separate deterministic question that `test_emextra_config.cu` settles over 200,000
draws per point and mixing it in would put two thirds of the 5 GeV events into a model this
port refuses. 20,000 events per case on the oracle's side and ten times that on the port's, over
which the campaign compares the secondary multiplicity, the summed kinetic energy and
z-momentum, the scattered lepton's energy and angle, the fraction of events with no photon, and
per species the yield, the rate of products above a tenth of the projectile energy, the
spectrum of the rest and the angular mean: **5,251 comparisons in twelve buckets, every one
inside its band, worst 3.72 sigma** (a pi0 yield, 0.5132 against 0.5333 on a 3 GeV photon on
lead), with 17 of 25,200,000 port events refused (0.0001%, all of them Bertini's own `kFate` and
`kSubModel`). Per bucket: multiplicity 3.01 over 126 points, summed kinetic energy 2.50 over 109
and its identity form 0.00 over 17, summed z-momentum 2.71 over 68 and its identity 0.02 over
58, scattered lepton energy 2.69 and angle 2.26 over 66 each, no-photon fraction 1.61 over 66,
species yield 3.72 over 1,638, hard rate 3.02 over 943, soft spectrum 3.59 over 1,019 and
angular mean 2.90 over 1,075. Twenty-eight species spectra had under five products on one side
and are counted and printed rather than compared - see below.

Five of those buckets are not a plain five-sigma
band on a pooled error, and the reason is written where each is taken: the summed energy is an
IDENTITY for `G4LowEGammaNuclearModel` (rms 1e-7 of its mean) and a random variable for the two
lepton models, and the test chooses by the oracle's own rms; a species' hard component is a
Poisson rate rather than part of its mean (docs/RISK.md V176); a fraction is compared with the
POOLED proportion, because the port's own `sqrt(p(1-p))` is zero exactly when its count is;
two means get the LARGER of Welch's error and an equal-variance error built on the larger of
the two spreads, because a spread from two samples is not a spread; and a species' spectrum is
compared only where both sides have five or more products, the thinner rows being counted and
printed with the widest gap among them rather than compared on one degree of freedom or dropped
in silence. docs/RISK.md V176 and V177 have what each of those cost before it was got right -
between them, five wrong answers of 67.79, 8.02, 7.54, 6.80 and 1e12 sigma, none of which was a
disagreement about physics.

**The campaign's oracle is regenerated with `G4GPU_EMEXTRA_EVENTS=20000` and not by default**,
because at 2,000 and above the dump dies inside the full dumper - docs/RISK.md V174, with the
four measurements that bound it. The default is one event per case, which proves every model is
reachable and every column is written, and `test_emextra_models.cu` prints LOUDLY how many
cases have an oracle under a hundred events and that those are not asserted statistically.
Twenty thousand and not two thousand since V177, and the whole 126-case campaign takes 4.9
minutes of Geant4 standalone, so the earlier economy bought nothing and cost a false 7.54.
Device probes, on sm_86, each instantiating an ENTRY POINT and never launched:
`emextra_xs_probe` 58 registers / 0-byte frame / 215,586 bytes gmem; `emextra_lepton_probe`
(`electron_nuclear` + `muon_nuclear`) 255 registers, **2,544-byte frame**, 240 bytes of spill
stores, 920 of spill loads, 672 bytes cmem[0], **65,528 bytes cmem[2]**; `emextra_photon_probe`
255 registers, 10,592-byte frame, 11,080 bytes of spill stores, 5,108 of spill loads, 664 bytes
cmem[0], 58,224 bytes cmem[2], 2,103,460 bytes gmem. The 8 kB of stack between the two probes is
P6 plus P3: the lepton probe's only de-excitation is the cascade's own, and a CONSTANT
`DeexciteChoice` lets ptxas drop the PreCompound arm entirely - docs/RISK.md V170. **The range
manager costs 96 bytes of frame**: the same probe calling the two MODELS rather than the two
processes is 2,448 bytes with 568 of spill loads, so wrapping them cost +96 and +352 and no
registers, which is the price of the window check and the model identity.

**The lepton probe fills the constant bank**: 65,528 of the 65,536 bytes sm_86 gives cmem[2],
which is where nvcc puts the function-scope `static const` tables this call tree reaches. It is
its own call tree's number and not the module's - the same probe compiled alone in a scratch
translation unit reports the same 65,528 and the same 2,448-byte frame - and it is not a wall
that fails a build: an 8 kB `__constant__` array added to that unit and read by a second kernel
compiled fine and landed in a different bank. What it does mean is that further constant data
inside this call tree will be placed in global memory instead, so P15 should read `-Xptxas -v`
after any change here rather than assume the tables stayed in constant.

**Not wired into a stepper.** P15 owns that, and the note it needs is short: `photonNuclear`
is a sub-process of `G4GammaGeneralProcess` and not a process on the gamma's manager, so the
gamma stepper reaches it through the general process's own `SelectHadProcess` and not through a
fourth discrete-process slot; `electronNuclear`, `positronNuclear` and `muonNuclear` ARE
ordinary processes on their particles' managers.

It was not done here because it is not a single call site. `G4GammaGeneralProcess::
BuildPhysicsTable` builds ONE summed cross section per material-cuts couple over four energy
zones, with the gamma-nuclear term - `sigN`, from `theGammaNuclear->GetCrossSectionDataStore()
->ComputeCrossSection(...)` - added into the same `sum` as Compton, Rayleigh, the photoelectric
effect and conversion, and each process's SHARE stored as a fraction in one of fifteen tables;
`PostStepDoIt` draws one uniform against the summed lambda and then walks those fractions, so
the photonuclear branch is `theGammaNuclear && q + GetProbability(14) <= 1.0`. Wiring it
therefore means adding a fifth term to `step_gamma`'s own summed table and a fifth fraction to
its selection, which is P1's structure and P15's decision, not a fourth discrete-process slot.
The three lepton processes have no such coupling: each is one process with one cross section and
one model, and `emextra::electron_nuclear` / `emextra::muon_nuclear` are already in P5's shape
for them - one call, the pdg decides which of `electronNuclear` and `positronNuclear` it is, and
the result says which model ran and whether anything was refused.

**And their energy window is inert, which is a thing to know before enforcing it.** With ONE
model registered, `G4EnergyRangeManager::GetHadronicInteraction` returns it without reading its
range - "VI shortcut: if only one interaction is registered skip all checks" - so the 1 PeV
`SetMaxEnergy` the two VD models carry stops nothing, and a 10 PeV muon is handed to
`G4MuonVDNuclearModel` in Geant4 exactly as it is here. `tests/test_emextra_models.cu` drives
1 PeV and 10 PeV through `muon_nuclear` and asserts that both find the model; what refuses them
is the >= 10 GeV FTF arm, by name, which is a different statement. The cross section is where
1 PeV does bite: `G4KokoulinMuonNuclearXS`'s table is a 61-node log vector from 1 GeV to 1 PeV
and `G4PhysicsVector::Value` clamps above the top node, so a 10 PeV muon's mean free path is a
1 PeV muon's. Neither of those is a P15 decision; both are recorded so that P15 does not add a
window Geant4 does not have.
#### 2.1.15 The inelastic process and the at-rest capture, wired (P15)

Everything in 2.1.10 to 2.1.13 is reached by a particle now. A proton, a neutron, a pion, a
kaon, a deuteron, a triton, a He3, an alpha and a real nuclide each draw an inelastic
interaction length from P2's cross sections, pick a model as `G4EnergyRangeManager` picks one,
and get a final state; a stopped mu-, pi-, K- or negative hyperon is captured.

| Geant4 class / function | QBBC | | Where |
|---|:--:|:--:|---|
| `G4HadronInelasticQBBC::ConstructProcess`'s model table - FTFP 3 GeV-100 TeV, Bertini 1-6 GeV (1-12 for pions), the Binary cascade 0-1.5 GeV, in that REGISTRATION order | y | **V** | `hadronic/inelastic_wiring.cuh`. Asserted against `ref/oracle/ftf_windows.csv`, which is the CONSTRUCTED process's own `GetModelName`/`GetMinEnergy`/`GetMaxEnergy`: 24 (model, emin, emax) triples over 11 species, exact |
| `G4HadronicBuilder::BuildFTFP_BERT`'s `if(bert)` - kaons and hyperons get FTFP from 3 GeV and Bertini from ZERO; anti-nucleons and anti-hyperons get FTFP at EVERY energy, because nothing calls `SetMinEnergy` on that instance | y | **V** | same. The anti-nucleon row is a line that is NOT there, and the oracle is what proves it: perturbing the floor from 0 to 3 GeV fails the test |
| `G4IonPhysics::ConstructProcess` - the light-ion reaction 0-6 GeV/n FIRST, then FTFP from 3 GeV/n, and the energy compared PER NUCLEON | y | **V** | same. `choose_hadronic_interaction`'s `Ekin/|A|` is P5's; what P15 supplies is the track's own baryon number, which for a `kGenericIon` is its A and not G4GenericIon's placeholder 1 |
| `G4EnergyRangeManager::GetHadronicInteraction` across an overlap | y | **V** | P5's, called from `step_hadron`. 30 overlap cells x 200,000 draws against `overlap_probability_upper` computed from the CSV's own emin/emax: worst **1.46 sigma** against a 5 sigma gate, and **0 mismatches** on the number of uniforms consumed |
| `G4ParticleInelasticXS` (p, d, t, He3, alpha - five data sets, five directories, two different high-energy Glauber-Gribov components), `G4NeutronInelasticXS`, `G4BGGPionInelasticXS`, `G4CrossSectionInelastic(GG hadron-nucleus)` for the kaons, `(GG nucl-nucl)` for GenericIon | y | **V** | `inelastic_wiring.cuh` + `host/hadronic_upload.cuh`. The MACROSCOPIC cross section - `sum_i n_i sigma_i` over a material's elements - against `ref/oracle/had_particlexs.csv` at the oracle's own node energies: **1,152 points, worst relative 0** |
| `G4HadronicProcess::PostStepDoIt` - the integral rejection first, then `SampleZandA` from the RECOMPUTED partial sums, then the model, then `do { ApplyYourself } while(!CheckResult)` bounded at 100, then the K0/anti-K0 mixing, then `FillResult` | y | **V** | `hadronic/interaction_apply.cuh`. The interaction RATE against the cross section: 24 (beam, material) cells, 400 tracks each, Poisson mean `sum(L_i/lambda_i)` over the realised path - worst **2.58 sigma** against a 5 sigma gate |
| `G4HadronStoppingProcess::AtRestDoIt` in the transport | y | **T** | `physics/stepper.cuh`'s dying branch through `had::at_rest_bucket`. 200 stopped pi- and 200 mu- in water: 197 and 200 reach `stopping::at_rest` (the other three pions decay in flight - see below), all capture, 1,639 and 1,772 atomic-cascade secondaries and 916 and 677 nuclear ones, with 173 of the 200 muons decaying in orbit |
| `G4NeutronGeneralProcess`'s inelastic sub-process | y | **T** | `step_neutral`. It was `HadronicRefusal::kNeutronInelastic` from P8d to P15 - the port's largest named hole, 18% of the interactions in water at 10 MeV and 51% in lead - and it is applied now. `NeutronSubTables::inelastic` is the data set `upload_neutron_tables` had always built and thrown away |
| `G4BinaryLightIonReaction::Interact` | y | **T** | P9e's, on main at 3ea5035, and called by `run_arm_light_ion` since P15's second pass. It was REFUSED BY NAME (`kLightIonCascade`) and the largest hole P15 had; over the test grid the refusals fell from 914 to 49, which were `Propagate`'s own - every one `FillVoidNucleusProducts`, the destroyed nucleus (docs/RISK.md V212) - and since P20 ported that branch the grid books none, and neither alpha beam of the B1 sweep has an interaction without a final state (V215-V216). `tests/test_inelastic_transport.cu` sections 9 and 10; docs/RISK.md V198 |
| `G4BinaryCascade::Propagate1H1` | y | **T** | P18's (2.1.10). It was **REFUSED BY NAME**, `kBinaryHydrogenTarget` - 107 of the grid's 156 refused interactions, and 8.5% of a 1 GeV proton beam's in water - and it is reached now through `run_arm_binary` with no wiring of its own, because `bic::apply_yourself` answers A == 1. The name is retired from the ledger. `tests/test_inelastic_transport.cu` section 7 runs p + H 20 times in 20 and asserts the charge and baryon number applied; the B1 sweep's proton_1000 goes from +14.12% (17.4 sigma) to -0.62% (-1.3 sigma) the neutron beam is unchanged at +0.7%, and alpha_4000 goes from +16.1% to +12.1%, the rest being `kLightIonCascade` (docs/RISK.md V206) |

**The design, and the measurement that forced it.** The models are not in the stepping kernels
and cannot be: docs/RISK.md **V188** and **V189** have the two halves. A stepper decides that an
interaction happens, chooses the model, and puts the track and the step into an
`had::InteractionQueue`; the engine bins the queue by model with the same counting sort the
species dispatch uses, and launches one of FIVE interaction kernels per non-empty bucket, in
chunks of the slot count. One slot is **2,020,152 bytes** since P9e's ion arm (`InteractionSlot`
1,481,056 + `ftf::entry::Workspace` 539,096; it was 1,604,928) and a queue entry is **392**; the
default pool is 128 slots, 246.6 MB, because the device stack decides what is left (V190), and
the queue is sized at `pool / 48 + 1024` - the per-launch stepping throttle's bound, a BOUND
rather than an estimate, since a track queues at most one interaction per launch.

**V189 is the finding worth reading twice**: every test of P9's, P10's, P11's and P12's models
is host-only, so no hadronic model in this port had ever been compiled as device code at all.
Four of them in one kernel is past ptxas - 22.6 GB of working set at 200 seconds, still climbing
- and one each compiles at 6.1 to 19.8 GB. Five translation units, `if constexpr` on the bucket
and the model. The device stack is READ OFF the five kernels' `localSizeBytes` rather than
written down (V196): 86,016 bytes a thread against `run_interaction<kBinary>`'s 81,584 until
P9e, 94,208 against `run_interaction<kLightIon>`'s 88,240 since, and 98,304 against
`run_interaction<kBinary>`'s 90,576 since P20 put `FillVoidNucleusProducts` in its tree (V218) -
the stepping kernels keep their 16,384 floor, which is the one a driver cannot enforce for them.

**What is refused, by name, with its rate.** Over the validation grid - 8 beams x 3 materials x
400 tracks - 156 charged-hadron interactions produced no final state since P9e (1,021 before), and
the ledger says why:

| refusal | count | energy | whose |
|---|--:|--:|---|
| `kLightIonCascade` - `Propagate` refused inside `Interact` (until P9e: every ion at or above **50 MeV per nucleon**; until P20: `FillVoidNucleusProducts`, the destroyed nucleus) | 49 (914); **0 since P20** | 15,759 MeV (387,270); 0 | P9's cascade, closed by P20 |
| `kBinaryHydrogenTarget` - `Propagate1H1`. **RETIRED by P18**: the arm is ported (2.1.10) and the name has left the ledger | 0 (107) | 0 (57,824 MeV) | P9, closed by P18 |
| `kInelasticSecondarySpecies` - a hyperon, a K0S/K0L, an anti-nucleus | 0 (3) | 0 (1,395 MeV) | P1's species set |

**Since P18 the grid books 50, every one of them `kLightIonCascade`** (16,056 MeV; the 49 above
was P15's run), and no hydrogen line: the 1 GeV proton in water runs 255 of its 256 queued
interactions, the 256th an integral-approach rejection, where P15 refused 31.

**Since P20 the grid books no `kLightIonCascade` at all, and no charged-hadron interaction
without a final state**: the alpha rows run every interaction they queue - 216 of 216 in water,
220 of 220 in bone - and what is left in the ledger over the whole grid is P12's at-rest row (55
stopped pi- and K- whose rest mass the capture's answer loses) and two secondaries of a species
`core/particle.cuh` has no row for. What
`kLightIonCascade` can still book is named by P20's BY-NAME rows (docs/RISK.md V212): a scheduled
decay whose `Decay()` returns the null `FillVoidNucleusProducts` dereferences, a capacity, a
species or an (A, Z) the cascade cannot carry.

The figures in brackets are the grid before P9e's `Interact` reached this branch. The first row
was not a corner and it decided a column of the B1 sweep: `G4BinaryLightIonReaction::ApplyYourself`
fuses below 50 MeV/n and calls `Interact` at or above it, QBBC gives an ion the light-ion
reaction to 6 GeV/n and FTFP from 3 GeV/n, and all three alpha beams of the sweep sit between, at
210, 400 and 1000 MeV per nucleon - measured, **195 of 215** alpha interactions in water were
refused. So `alphaInelastic`, `dInelastic`, `tInelastic`, `He3Inelastic` and `ionInelastic`
stayed inactivated on both sides of every like-for-like column while it was missing, and came off
both together when it landed (docs/RISK.md V192, V198). `protonInelastic` and `NeutronGeneralProc`
had come off in P15's first pass.

**The refusal ledger has two groups now and they must not be added.**
`kNeutronInelastic` and `kChargedHadronInelastic` say how MUCH is missing, one booking per lost
interaction with the projectile's kinetic energy; the eleven `kLightIonCascade`-and-neighbours
entries say WHY, and every one of them is a second booking on an event already in the first.
The run's report prints them under separate headings and `had::HadronicRefusal`'s own comment
says so where a reader will hit it.

**Two things the anti-vacuity pass found that were not in the code under test.**

- **A rate check built from the port's own cross section agrees with itself when the cross
  section is doubled.** The Poisson comparison above was written against
  `inelastic_xs_per_volume` - the same function the stepper draws from - so perturbing it to
  `return 2 * v.value` moved the expectation and the observation together and the test passed at
  the same 2.58 sigma. docs/RISK.md V52 for the second time in this project. The fix is the
  1,152-point comparison against `had_particlexs.csv` above: 3a asks whether SIGMA is Geant4's
  and 3 asks whether the LENGTH is drawn from that sigma, and only together do they mean
  anything.
- **`tests/test_step_hadron.cu`'s refusal comparison could not fail.** It launches its kernel
  twice to prove block-size determinism and both launches book into one ledger, so the device's
  counters were twice the host's for any refusal that fired - and none ever had. The first
  refusal to fire read `host 3, device 6`. The ledger is snapshotted and rewound around the
  second launch now, and the two launches' own contributions are compared against each other as
  well, which is strictly stronger than what was there.

**And one that was.** `max_secondaries_per_step` reserved four output slots for every species.
One 4 GeV proton interaction in compact bone emits **29** secondaries. The hadronic rows are 48
now - measured, with a tripwire in the test - and the EM rows are untouched at four, so B1's
gamma gate schedules byte for byte as it did. A hadron run wants 32 live tracks an event rather
than 4 to pay for it; `ref/proton/proton_depth.cc` sets it and `tools/b1_sweep.ps1` sets
`G4GPU_LIVE_PER_EVENT` for the proton and alpha beams only.

**And the one the sweep found, which was in neither the code under test nor the tests.** The
Geant4 side of every like-for-like column inactivates `dInelastic`, `tInelastic`, `He3Inelastic`,
`alphaInelastic` and `ionInelastic` - written down three paragraphs above as the right thing to
do while `Interact` is refused - and the **port kept its own copies ON**. So an ion drew an
interaction length, reached the interaction, was refused by name, and was disposed of by being
killed with its kinetic energy deposited *at the point of the refusal*, while the Geant4 column
carried the same ion to the end of its range. Measured on 20,000 alpha events at 840 MeV:
**10,266 of 11,223 queued interactions refused (91.5%), carrying 6.03e6 MeV - 36% of the beam's
entire kinetic energy - deposited upstream of the volume the dose is scored in.** The first full
sweep read that beam at **-39.27% (-201.8 sigma)**, and the 1600 and 4000 MeV beams at +81.50%
and +535.83% because there the refusals land *inside* the trapezoid instead of upstream of it.

`HadronicWiring::ion_inelastic` (`had::is_ion_inelastic_species`,
`TransportEngine::SetIonInelastic`, `G4GPU_ION_INELASTIC=0`) switches exactly the five species
`G4IonPhysics::ConstructProcess` gives their own UI names, so both columns can hold the same set
off. It is keyed on the species rather than on `InelasticChannel` because the channels do not
split there: the proton shares `kParticleInelastic` with d/t/He3/alpha, and `protonInelastic` is
a name the ion column must not switch. docs/RISK.md V192 has the measurement; the disposal itself
is unchanged and is still wrong in the same way for every refused interaction, the proton's
`Propagate1H1` included, which is why proton_1000 is reported with its rate rather than tuned.

**And three arms that misread what a model said** (docs/RISK.md V197), found by reading P9e's
`BlirRefusal` beside this package's wiring of its own. The Binary arm tested four of
`BicRefusal`'s six flags and applied the other two - a nucleus that could not be built, a
`Propagate` that refused - as final states; it tests `any()` now. And the Bertini and FTFP arms
did the opposite: `G4CascadeInterface::NoInteraction` and `G4VPartonStringModel::Scatter`'s
1,000-attempt fallback are Geant4's own answers, the primary alive or re-emitted whole, and both
were booked as refusals - whose disposal kills the track and deposits its energy on the spot.
Sections 7 and 8 of `tests/test_inelastic_transport.cu` assert all three with cases whose answer
is known in advance, and check WHAT was applied rather than only that something was.

**And one that the sweep found and no test could have** (docs/RISK.md V199). `fill_result`
snaps every secondary onto its definition mass, adding `m_dynamic - m_definition` to its kinetic
energy, and takes the definition masses from `slot.pdg_mass` - which `run_inelastic` refills and
`run_at_rest` never did. So every at-rest capture was snapped against the previous interaction's
masses or a fresh slot's zeros, and a proton from a pi- capture left with 938 MeV it never had.
The B1 sweep's proton_1000 read +29.2% (9.8 sigma) on it; section 5 of the transport test now
poisons the array with zeros, runs `fill_result` as the kernel does and asserts each secondary
moved by its own mass difference and nothing more (1,761 and 1,249 wrong snaps with the fix
removed). A total-energy balance priced with the same definition masses was blind to it by
construction, which is why seventy thousand balanced interactions did not find it.

**Two engine findings the same pass turned up, neither of them physics.** The GenericIon stepping
unit - one kernel on its own, the shape V65 had found always compiles - died in ptxas at -O3, -O2
and -O1 from 2bad77b on. Isolated commit by commit with that one kernel (docs/RISK.md V195): one
refusal booked as `book_refusal(books, cond ? A : B, e)` crashes it, and the same booking as an
`if`/`else` compiles at -O3 with the 3,952-byte frame it had before; and `build_engine_unit.bat`
had been reporting "-O2" for ptxas's default, which is -O3. And the interaction kernels' stack
reservation is read off their `localSizeBytes` now rather than written down as 86,016, which is
the only form of it that covers P9e's `Interact` by construction - after two probes showed that
this driver raises the limit ITSELF for a kernel ptxas can size and faults only the recursive
kind (docs/RISK.md V196, which scopes P9e's V183).

**The numbers.** `tests/test_inelastic_models.cu`: 24 (model, window) triples exact against
`ftf_windows.csv`, 440 (species, energy) cells, 30 overlaps at 200,000 draws each, worst 1.46
sigma, 0 draw-count mismatches. `tests/test_inelastic_transport.cu`: 1,152 cross-section points
at worst relative 0; 24 rate cells at worst 2.58 sigma; baryon number and charge exact on every
interaction with no refused secondary; the at-rest hook on 400 stopped tracks; and section 6,
which holds `ion_inelastic` off and on across seven species and asserts that the five ions queue
nothing off and something on while the proton and the pion queue the same 93 and 221 either way.
Eight perturbations on the first test and six on the second, all fourteen detected - the two new
ones being the gate written without the species predicate (5 failures, every ion row) and the
predicate widened to every species (2 failures, the two non-ion rows).

#### 2.1.16 The photon's, electron's, positron's and muon's nuclear interactions, wired (P19)

Everything in 2.1.14 is reached by a particle now. A photon between 2 m_e and 100 MeV, an
electron or positron above its material's electro-nuclear threshold and a muon of any energy each
carry their `G4EmExtraPhysics` process in the step; an interaction that happens goes through a
queue of its own to a kernel that runs P13's entry point and applies the final state as
`G4HadronicProcess::FillResult` applies it.

| Geant4 | QBBC | | Where |
|---|:--:|:--:|---|
| `photonNuclear` inside `G4GammaGeneralProcess`: one summed total, one length uniform, one selection uniform, photonNuclear the TOP slice - in zone 2 `q > P9` on table 9 itself since P21 | y | **T** | `step_gamma` (`physics/stepper.cuh`) with `had::gamma_general_p9` in zone 2 (P21) and `had::photon_nuclear_xs` in zone 3 and with the general process off, and `had::gamma_nuclear_slot` (`hadronic/emextra_wiring.cuh`). No uniform is added: with no photo-nuclear term the step is P1's to the bit - `tests/test_emextra_transport.cu` section 1, tolerance zero, below 2 m_e in all four B1 materials (air at 0.8 MeV, where argon is open, included) and in water up to table 9's last 1.0 node (11.0799 MeV; 11.07 MeV tested); each photon's two uniforms replayed on the host, 0 on the wrong branch (section 2); the sweep's gamma_1 row identical before and after P19 to every digit |
| table 9 - `(sigConv + sigComp + sigPE)/sum` at the 51 nodes of `G4PhysicsLogVector(minEEEnergy, minMMEnergy, 50, false)`, 1.0 where sigN = 0, read by `LogVectorValue` (`BuildPhysicsTable`, `GetProbability(9)`) | y | **T** | `had::GammaGeneralTable9`, built at upload by `host::build_emextra_host_tables` from this port's cross sections at Geant4's own nodes, read by `had::gamma_general_p9` (P21). Against the running process's own stored table (`tests/test_emextra_wiring.cu` section 8, `ref/gammagp`): the 204 nodes to the bit, exactly 1.0 at the same nodes, sigN the same at every node, 1 - P9 within the EM lambda tables' 0.43% (V225). Geant4's photonNuclear counts at forty million follow their own table (z -1.84 to +1.20 over twelve points) and the port's at a million follow Geant4's (z -1.15 to +1.75); against sigN/sum Geant4's part by up to 293 sigma (docs/RISK.md V209, V224) |
| table 9's edge: photonNuclear selected where the data store's cross section is exactly 0 - 11.08 to 11.50 MeV in water, 5.32 to 5.50 in compact bone, 3.69 to 4.00 in A-150 - and `SampleZandA` on all-zero partial sums, the material's first element | y | **T** | `had::run_emextra` applies it when `had::gamma_general_selects_nuclear` says the general process could have made the choice, and books `kEmExtraRefused` for an empty store anywhere else; counted per run (`kEmxTable9Edge`). Geant4 5,951 of forty million first interactions at 11.2 MeV in water (z -0.09 against its table), the port 151 of a million (z +0.18); 134 edge entries run on water's first element, 0 tripwires (P21, V224) |
| zone 3 (>= 100 MeV): table 14 = table 13 when `sigM` = 0, photonNuclear unreachable, its share a conversion | y | **T** | `GammaNuclearSlot::kConversion`, counted per run. docs/RISK.md **V207**, measured in the running Geant4 with `ref/gammagp/`: 0 of 1,000,000 at 100, 150 and 500 MeV in water and 100 and 500 MeV in bone, where the share is 1,346 to 7,407; 1,380 and 1,734 at 99.9 MeV |
| `/process/em/UseGeneralProcess false` - photonNuclear a competitor at every energy | (off) | **T** | `had::GammaGeneralProcess::kOff`, `TransportEngine::SetGammaGeneralProcess(false)`, `G4GPU_GAMMA_GENERAL_PROCESS=0`: the study configuration in which Bertini's photon arm and the QGS refusal are reachable |
| `electronNuclear`, `positronNuclear`: discrete competitors, LAST on the manager; `fHadNoIntegral` (`isLepton`); the target from the PRE-step energy's partial sums | y | **T** | `step_lepton` with `had::emextra_length`. One uniform if and only if the cross section is positive, so a lepton below its material's threshold keeps its stream (section 1: e- at 5 MeV and e+ at 7.2 MeV in water, 0 of 20,000 steps differ). The rate along the realised path in bone against `sum L_i sigma(E_pre,i)`: 100 of 92.5, 35 of 27.8, 90 of 91.1, 25 of 27.3 (section 3) |
| `muonNuclear`: one process on both muons; the Kokoulin table clamped below 1 GeV, so a length every step | y | **T** | `step_hadron`'s muon branch (`is_muon` folds away in the other eleven `run_step_hadron`s); section 4 |
| `G4HadronicProcess::PostStepDoIt` for the four: no integral rejection, `SampleZandA` from the partials at `ekin_pre`, the isotope at the post-step energy, `do { ApplyYourself } while (!CheckResult)` to 100 with the default (2%, 1 GeV) levels, K0 mixing | y | **V** | `had::run_emextra` (`hadronic/interaction_apply.cuh`); `tests/test_emextra_wiring.cu` section 6 on the host, and queued entries run through it in `tests/test_emextra_transport.cu` section 5 |
| `FillResult` | y | **V** | `had::fill_result_into`, the in-place transcription of P5's `fill_result` (whose 20.6 kB by-value return would sit on the drain's stack): 0 of 4,000 cases differ from it |
| the queue and the model call | - | **T** | a SECOND `InteractionQueue` (`HadronicWiring::emx_queue`, 131,072 entries = 49.0 MB) and two drain kernels that read its cursor ON THE DEVICE - `run_emextra_drain<kPhotoNuclear>` and `<kLeptoNuclear>`, `host/transport_run_int_photonuclear.cu` and `..._leptonuclear.cu`, in build_engine.bat's serial pass. No host synchronisation: a photon run pays two launches an iteration |
| per-material and per-element thresholds | - | **T** | `host/hadronic_upload.cuh`: `G4GammaNuclearXS`'s last leading-zero node and `max(EMi, ThresholdEnergy(Z, N))`, below which every element's cross section is exactly zero - so the steppers skip the call and the uniform there, and the store skips the element. Water: 11.499 MeV (photon), 7.296 MeV (lepton). Since P21 the photon's zone-2 skip is table 9's own: its last leading 1.0 node (11.0799 MeV in water), at and below which the table is exactly 1 |

**What is refused, by name.** Five `had::HadronicRefusal` entries, appended under P15's rule: the
SIZE rows `kPhotoNuclear` and `kLeptoNuclear` (one booking a lost interaction, the projectile's
kinetic energy on it) and the WHY rows `kPhotoNuclearQgs`, `kLeptoNuclearFtf` and
`kEmExtraRefused`.

| refusal | reachable in QBBC? | rate |
|---|---|---|
| `kPhotoNuclearQgs` - the photon's `G4QGSModel<G4GammaParticipants>`, 3 GeV - 100 TeV | **no**: photonNuclear is never selected above 100 MeV (V207) | 0 by construction; 20 of 20 at 10 GeV through `run_emextra` directly (host test) |
| Bertini's photon arm, 199 MeV - 6 GeV | **no**, for the same reason | runs, with the general process off |
| `kLeptoNuclearFtf` - the VD models' pi0-into-FTF arm, equivalent photon >= 10 GeV | only from a lepton above 10 GeV | 9 of 200 interactions of a 30 GeV electron (host test); unreachable in every B1 beam |
| `kEmExtraRefused` - any other P13 refusal | yes | **0** of 835 + 31, 1,177 + 46 and 852 + 84 photo- + lepto-nuclear interactions in the sweep's gamma_100, e-_100 and e-_1000 |
| `kInelasticQueueFull` + the SIZE row | tripwire | a four-entry queue: 8,891 refusals booked in both groups and disposed of (section 6) |

**Frames** (CUDA 12.9.86, `-Xptxas -v`, every unit at -O3; docs/RISK.md V210): the two drains
11,936 and 4,112 bytes (11,952 and 4,128 since P21's table 9, docs/RISK.md V224), both under the
16,384-byte stepping stack, so a photon run never raises it for them; they run in P15's slot pool,
which does not grow. `run_step_gamma` 3,856 bytes against main's 3,776 (3,840 since P21) and
`run_step_lepton` 4,976 against 4,928, their wiring `__grid_constant__`. The
lepto-nuclear drain's constant bank 2 is 65,532 of 65,536 bytes. In a custom-hook project the two drains
compiled into the project's own object with P15's five until P21, at 18.7 and 19.4 kB - past the
stepping stack, so the driver raised it at the first drain launch (V210). Since P21
`tools/gen_hook_units.ps1` makes every kernel of the engine's `extern template` block a unit of
the hook's own, the seven that carry models compiled one at a time as the engine's are, and each
lands on the engine's frame - the drains at 11,920 and 4,112 bytes for `QualityFactorScoring`,
11,936 and 4,112 for `CellTap` on b937164's source, and on P21's final one 11,936 and 4,128 and
the engine's own 11,952 and 4,128 - and the project's own object compiles in 20 s (docs/RISK.md
V222).

**And three things measured in the general process that this package did not change** - docs/RISK.md
V208 (no Rayleigh scattering above 2 m_e there; the port's photon has it), V209 (the photo-nuclear
share is a 51-node linearly interpolated table there and the cross section here: 16% apart at
22 MeV in compact bone, with the recipe for the table) and V211 (a photon or electron beam above
the resonance now queues P15 interactions through its hadrons and pays V190's stack raise:
gamma_100's loop 1.9 s -> 10.4 s). The 2.2 row for `G4EmExtraPhysics` says "Not wired into a
stepper"; this subsection retires that. P21 closed V208: from 2 m_e up the port's photon has no
Rayleigh term under the general process either, and B1's gate moved by -0.0038 +/- 0.0044 pGy on
five paired seeds (docs/RISK.md V223). And V209: in zone 2 the photon goes to a nucleus at table
9's rate (V224); what is still not the general process - its zone totals and EM fractions, which
are tables too - is V225.

#### 2.1.17 The strange species on tracks (P23a)

The sixteen strange species QBBC transports - K0S, K0L, lambda, sigma+, sigma-, sigma0, xi0, xi-,
omega- and the seven anti-hyperons - are tracks since P23a, stepped by TWO group kernels
(`run_step_strange<true/false>`, one unit each; docs/RISK.md V240 has the kernel-count
measurement). Before it every one was refused at emission by name and fatal as a primary.

| Geant4 | QBBC | | Where |
|---|:--:|:--:|---|
| charged: `G4hIonisation` scaled from the proton (sigma+, anti_sigma-, anti_xi-, anti_omega-) or the antiproton (sigma-, xi-, omega-, anti_sigma+), `UrbanFluc`, the shared "ionmsc" Urban msc (`G4EmBuilder::ConstructBasicEmPhysics` on `sHeavyChargedPart`) | y | **V** | `step_hadron` with the track's species as data and sigma+ as the STRUCTURAL species (`kernel_type`); `test_species` holds all eight to the representative and to `species_processes.csv`; `test_hadron_range` tapes all eight against `strange_hadron_tables.csv` (11,844 points) |
| a derived species reads its base's `IonisationTable()` - splined - not its DEDX table (`G4LossTableManager::CopyTables`) | y | **V** | `HadronRangeTable::ioni_d2`; for the antiproton's four the 1-10 keV band went from 6.4% to 0.000% (docs/RISK.md V242) |
| neutral: `Transportation, Decay, hadElastic, <name>Inelastic`, at rest `G4Decay` or `G4HadronicAbsorptionFritiof` | y | **V** | `step_neutral_strange`; `test_strange_tracks` sections 1, 5, 6 |
| hadElastic: `G4HadronicBuilder::BuildElastic` - GG + `G4HadronElastic` - on K0S/K0L, sHyperons, sAntiHyperons | y | **V** | `ElasticChannel::kGheishaKaon`; per volume against `G4HadronicProcessStore`, 5,184 points, worst 5.4e-16 |
| `<name>Inelastic`: GG; Bertini 0-6 GeV + FTFP 3 GeV-100 TeV (K0S/K0L, hyperons), FTFP 0-100 TeV (anti-hyperons) | y | **V** | `inelastic_channel`/`inelastic_models`; windows equal `strange_scope.csv`'s for all 14; per volume 5,184 points, worst 5.2e-16; queued and balanced in `test_inelastic_transport` (14 beams, 3 materials) |
| `G4Decay` in flight and at rest; sigma0/anti_sigma0 at their first step | y | **V** | `decay_in_flight_length`; mean free path against `G4Decay::GetMeanFreePath` on a real G4Track, 5,184 points, worst 4.0e-16; 8,181 decays charge-, baryon- and energy-exact (2.4e-14) |
| K0S/K0L: Bertini's `IsApplicable` deviate before the model choice (G4EnergyRangeManager.cc:82) | y | **V** | `had::range_manager_draws_is_applicable`; counted, one uniform more than a lambda's at 1, 4.5 and 50 GeV |
| a Bertini hyperon secondary (`a` = baryon number, `z` = charge) | y | **V** | `had::secondary_is_nucleus`: it was emitted as a NEUTRON/proton/ion-without-nuclide and failed CheckResult's off-shell test (had006) - docs/RISK.md V241 |
| primaries | y | **T** | `species_disposition` is the list, so `/gun/particle sigma-` etc. are accepted by `G4RunManager::CheckSpecies` and `BeamOn` |

**Refused by name, where they remain:** the anti-neutron (`kAntiNeutronSecondary`, P23c's
species - a daughter of the anti-lambda and through it the anti-sigma0 and anti-xi0) and every
charm or bottom hadron (`kBcHadronSecondary`, `is_bc_hadron_pdg` - they have decay tables and
no `ParticleType`). Both used to be lumped into `kDecayChannel` / `kInelasticSecondarySpecies`.
`G4GPU_STRANGE_TRACKS=0` refuses the sixteen at emission as before P23a (a study knob; the beams
of docs/RISK.md V244 use it to measure the strange species' share).

#### 2.1.18 The eta and the eta' on tracks (P31)

The eta (221) and the eta' (331) - the only codes of the ledger's "no ParticleType row" group on
the three FTFP beams and the two C12 rows (docs/RISK.md V278) - are ParticleType 45 and 46 since
P31, stepped by the neutral group kernel. Before it every one was booked at emission with its
kinetic energy, and its rest mass, which its decay hands to photons and pions, was lost too.

| Geant4 | QBBC | | Where |
|---|:--:|:--:|---|
| `G4Eta`, `G4EtaPrime`: 0.547862 and 0.95778 GeV, neutral, spin 0, lifetime 0.0 ns, not stable | y | **V** | `particle_def` rows (the masses as `x*GeV` products, FTFP's own doubles); `test_species` against `species_tables.csv`, `test_wiring`'s round trip over `decay_applicable.csv` |
| process list `Transportation, Decay` - no hadElastic (`G4HadronElasticPhysics`'s lists hold neither), no inelastic (`G4HadronInelasticQBBC`'s neither), no EM (neutral) | y | **V** | `elastic_channel`/`inelastic_channel` answer `kNone` explicitly; `test_strange_tracks` section 1 against `species_processes.csv`, section 3 against `G4HadronicProcessStore`'s zeros (`strange_tracks_xs.csv`) |
| `G4Decay` with a zero lifetime: DBL_MIN mean free path in flight, 0 at rest | y | **V** | `step_neutral_strange` as for sigma0; section 3's mean free path to the DBL_MIN sentinel, section 6's decays balanced in charge, baryon number and energy, in flight and at rest |
| the emission: FTFP's string products, the Binary cascade's and the light-ion reaction's resonance decays, and the eta_prime's own eta | y | **V** | `emit_interaction_result` and `emit_decay_products` push a rowed code as a track; `test_strange_tracks` section 7 |

`G4GPU_STRANGE_TRACKS=0` leaves both on tracks (they are not strange).


### 2.2 What QBBC needs and is not there

| QBBC constructor | needs | status |
|---|---|:--:|
| `G4HadronElasticPhysicsXS` | process `G4HadronElasticProcess`; cross sections `G4BGGNucleonElasticXS`, `G4NeutronElasticXS`, `G4BGGPionElasticXS`, `G4ChipsProtonElasticXS`, `G4ComponentGGHadronNucleusXsc`; final states `G4HadronElastic`, `G4ChipsElasticModel`, `G4ElasticHadrNucleusHE`, `G4AntiNuclElastic` | XS partial (above), **final state absent**. *(P23b: it ALSO builds a hadElastic - `G4HadronElastic` on the Glauber-Gribov component, 0-100 TeV - on the K0S, K0L, six hyperons, six anti-hyperons and thirty b/c hadrons, through `G4HadronicBuilder::BuildElastic` (G4HadronElasticPhysics.cc:168, 199, 200, 204). Their elastic cross section is **V** (`test_strange`, bit-exact); P5's `G4HadronElastic` final state is general; P23a hands it the K0S, K0L and fourteen hyperons (2.1.17). docs/RISK.md V226)* *(P23c: pbar, nbar and the four light anti-ions - `G4ComponentAntiNuclNuclearXS` with `G4HadronElastic`/`G4AntiNuclElastic` - are **V** and wired, V251-V252)* |
| `G4HadronInelasticQBBC` | `G4HadronInelasticProcess`; `G4ParticleInelasticXS`, `G4BGGPionInelasticXS`, `G4NeutronInelasticXS`; models `G4BinaryCascade`, `G4CascadeInterface` (Bertini), `G4TheoFSGenerator` + `G4FTFModel` + `G4ExcitedStringDecay` + `G4QGSModel`, `G4PreCompoundModel`, `G4GeneratorPrecompoundInterface`, `G4ExcitationHandler` | cross sections **V** (2.1.1); `G4ExcitationHandler` **V** (2.1.3); `G4PreCompoundModel` **V**, `G4GeneratorPrecompoundInterface` **P** (2.1.4); the FTFP chain **P** (2.1.11, 2.1.11b: the strong-resonance decay is written since P11d part 2; the anti-nucleus hand-over is refused on P6's side); `G4BinaryCascade` **P** (2.1.10: `Propagate` runs for nucleons and pions; `G4BinaryLightIonReaction::Interact` and the hydrogen target are refused - both since ported, by P9e and P18); `G4CascadeInterface` (Bertini) **P** (2.1.12); `G4HadronInelasticProcess` itself and its wiring into the steppers: **none** |
| `G4HadronInelasticQBBC`, its strange and heavy beams: `G4HadronicBuilder::BuildKaonsFTFP_BERT`, `BuildHyperonsFTFP_BERT`, `BuildBCHadronsFTFP_BERT` (+ `BuildDecayTableForBCHadrons`) | per species: Bertini 0-6 GeV and FTFP 3 GeV-100 TeV for K+-, K0S, K0L and `sHyperons`; FTFP at every energy for `sAntiHyperons` and `sBCHadrons`; `G4CrossSectionInelastic(G4ComponentGGHadronNucleusXsc)` for all; the b/c decay tables | measured, not read: `strange_scope.csv` (P23b, docs/RISK.md V226). Cross sections **V** for every one (2.1.1); Bertini **V** for K0S, K0L and all six hyperons (2.1.12, V227 reverses V139); FTFP rows run for K0S, K0L, the hyperons and anti-hyperons (2.1.11b: 180 of 180 sweep points, lambda/anti-lambda/K0L/K0S statistically against Geant4); the b/c projectile arm is **not exercised** (not P23b's); decay tables **V** (3). Transport: **the sixteen strange species since P23a** (2.1.17); the b/c hadrons stay refused by name (`kBcHadronSecondary`) |
| `G4IonPhysicsXS` | `G4ParticleInelasticXS`, `G4BinaryLightIonReaction` | cross section **V** (2.1.1); `G4BinaryLightIonReaction` **P** (2.1.10: the fusion arm, `Interact` refused); FTFP for ions **P** (2.1.11b); not wired |
| `G4IonElasticPhysics` | `G4ComponentGGNuclNuclXsc`, `G4NuclNuclDiffuseElastic` | **V**, wired for every real nuclide *(P25: `had::ElasticChannel::kIonDiffuse`; 2.1.7's ionElastic row; docs/RISK.md V267-V270)* |
| `G4StoppingPhysics` | `G4HadronStoppingProcess`, `G4HadronicAbsorptionBertini`, `G4HadronicAbsorptionFritiof`, `G4MuonMinusCapture`, `G4EmCaptureCascade` | the process, the element selection, the atomic cascade, muon capture with its bound decay and the Bertini absorption arm **V/P** (2.1.13); `G4HadronicAbsorptionFritiof` **P** - now RUNS through P11d's `ftf_entry.cuh` (P12b): over 1,000,000 at-rest calls, 48.02% produce a real final state, 40.00% are the four anti-nuclei that this workspace cannot take and that come back unnamed (V166), and 11.98% are refused by name - `G4DecayStrongResonances` and P6's `GeneratorPrecompoundInterface`. Not wired into a stepper *(P23c: in the transport's workspace every anti-nucleus capture now reaches a final state but the 2.46% `anti_residual_unbound` (anti-He3 on hydrogen up to 36%); pbar and nbar met no P6 refusal in 4,800 calls before or after. docs/RISK.md V253)* |
| `G4NeutronTrackingCut` | `G4NeutronKiller` | **T** - and the class is not the answer. With `EnableNeutronGeneralProcess = 1` this constructor `return`s without creating a `G4NeutronKiller`; the cut is the two lines at the top of `G4NeutronGeneralProcess::PostStepGetPhysicalInteractionLength`. Ported in `step_neutral`, before geometry and before the cross section, and it **deposits nothing** - `theTotalResult->Initialize(track)` zeroes both energy deposits, so the neutron's kinetic energy is discarded rather than given to the volume. The engine books it (`RunStats::neutron_killed_energy`) because Geant4 does not conserve energy across this either and the only way anyone finds out is a printed number. *(P8d: with the flag OFF - which is the stage-1 reference, and is reachable, docs/RISK.md V60 - `G4NeutronTrackingCut` does build a real `G4NeutronKiller`, and the run prints `TimeCut(ns)= 10000  KinEnergyCut(MeV)= 0`: the same two numbers. So the one line in `step_neutral` is right for both configurations and `P` became `T` without any code changing.)* |
| `G4EmExtraPhysics` | gamma-nuclear (`G4GammaNuclearXS`, `G4LowEGammaNuclearModel`, LEND), electro- and muon-nuclear (`G4ElectroVDNuclearModel`, `G4MuonVDNuclearModel`), 18 neutrino classes, `G4SynchrotronRadiation`, `G4AnnihiToMuPair`, `G4GammaConversionToMuons`, `G4eeToHadrons`, `G4MuonToMuonPairProduction` | **V/P** (2.1.14, P13). All four processes, all three cross sections and all four final-state models, plus `G4PhotoNuclearCrossSection` and `G4LightTargetCollider` which this row did not name and which the chain cannot do without. The two lepton models are `P` for their >= 10 GeV pi0-into-FTF arm. The high-energy generator this row does not name is `G4QGSModel<G4GammaParticipants>`, NOT FTFP, and it is refused by name over 3 GeV - 100 TeV (docs/RISK.md V169). The neutrinos, the synchrotron, the three mu-pair/hadron channels and LEND are OFF in QBBC and each one's absence from the run is asserted rather than assumed. Not wired into a stepper: P15's, and 2.1.14 says what it needs to know |

### 2.3 The model tree, by size

`de_excitation` is section 2.1.3 - its default-configuration subset is transcribed and
validated. Every other one of these is at zero. `de_excitation`, `cascade` and
`binary_cascade` are the ones QBBC actually runs for a proton in water; `particle_hp`,
`inclxx`, `lend`, `im_r_matrix`, `qmd`, `abla`, `parton_string` are alternatives other lists
select.

```
  de_excitation      232      particle_hp        250      inclxx             163
  cascade            119      im_r_matrix        108      parton_string       37
  pre_equilibrium     29      binary_cascade      26      radioactive_decay   24
  lend                23      coherent_elastic    19      lepto_nuclear       16
  qmd                  8      abla                 6      fission              5
  theo_high_energy     3      abrasion             2      em_dissociation      1
  gamma_nuclear        1      quasi_elastic        1
```

`cross_sections/` 65 headers: 3 ported (above), 62 not.
`management/` 15, `processes/` 18, `stopping/` 11, `util/` 53: **0 ported.**

### 2.4 The process framework and the elastic final states (package P5)

Everything here is `V`: transcribed, checked by a registered test, and not yet reached by a
particle, because no species is stepped through a hadronic process until P8 wires one in.

| Geant4 class / function | QBBC | | Where |
|---|:--:|:--:|---|
| G4HadronicProcess::PostStepDoIt / FillResult / CheckResult / CheckEnergyMomentumConservation | y | **V** | `hadronic/process.cuh` |
| G4HadronicProcess::BuildPhysicsTable (the G4HadXSType choice and the integral-approach rejection) | y | **V** | same |
| G4EnergyRangeManager::GetHadronicInteraction | y | **V** | same |
| G4CrossSectionDataStore::ComputeCrossSection / SampleZandA | y | **V** | same |
| G4HadProjectile, G4Nucleus (what the elastic models read of it) | y | **V** | same |
| G4HadFinalState, G4HadSecondary | y | **V** | same |
| G4HadronicInteraction::GetFatalEnergyCheckLevels | y | **V** | same |
| G4HadronElasticProcess::PostStepDoIt | y | **P** | `hadronic/elastic/elastic_process.cuh` |
| G4RToEConvForProton::Convert | y | **V** | same |
| G4HadronElastic::ApplyYourself / SampleInvariantT / GetSlopeCof | y | **V** | `hadronic/elastic/hadron_elastic.cuh` |
| G4ChipsElasticModel::SampleInvariantT | y | **V** | `hadronic/elastic/chips_elastic.cuh` |
| G4ChipsProtonElasticXS (GetChipsCrossSection, CalculateCrossSection, GetPTables, GetTabValues, GetQ2max, GetExchangeT, GetSlope) | y | **V** | same |
| G4ChipsNeutronElasticXS (the same seven) | y | **V** | same, tables in `elastic/chips_neutron_lowe.hh` (422 isotope rows) |
| G4ElasticHadrNucleusHE (SampleInvariantT, FillData, FillFq2, HadrNucDifferCrSec, DefineHadronValues, GetHadronNucleonXsc*) | y | **V** | `hadronic/elastic/elastic_hadr_nucleus_he.cuh` |
| G4NuclNuclDiffuseElastic::SampleInvariantT / SampleCoulombMuCMS / InitDynParameters | y | **P** | `hadronic/elastic/nucl_nucl_diffuse_elastic.cuh` *(P25: reached on the transport's path through `elastic_apply` for every real nuclide and replayed against Geant4's own ionElastic PostStepDoIt to the last bit, 2,728 calls and 120,000 campaign calls, docs/RISK.md V269; still **P** for the unreachable angle table refused below)* |

`tests/test_hadronic_process.cu` and `tests/test_elastic_models.cu`, against
`ref/oracle/elastic_*.csv` from `ref/dump/dump_elastic.cc`.

**How the G4ElasticHadrNucleusHE tables are checked, and why not directly.** The plan asks for
its initialisation tables to be dumped and matched. They cannot be: `G4ElasticData`'s `R1`, `R2`,
`Pnucl`, `Aeff` and its `fCumProb[NENERGY]` are all **private**, `fElasticData[NHADRONS][ZMAX]`
is a private static, and every function that builds or reads them - `FillData`, `FillFq2`,
`HadrNucDifferCrSec`, `DefineHadronValues`, `GetLightFq2`, `HadronNucleusQ2_2`,
`HadronProtonQ2` - is private too. `SampleInvariantT` is the class's only public door, and
editing the Geant4 install to widen it would invalidate the oracle it is the oracle of. So the
port builds the same tables (`he_fill_data`) and they are validated *through* the sampler:
bitwise on `-t` over 1408 points, which is sensitive enough that changing the tables' mb->GeV^-2
constant from 2.568 to 2.5681 - four parts in 100,000 - moves `-t` by 1.2e-5 and fails five
assertions. That is measured, not assumed. It is nonetheless coverage of the table entries those
1408 points reach and not of every entry, and it is the reason this row says so.

**The numbers.** The four elastic samplers are compared under a prescribed eight-value uniform
cycle, which makes `SampleInvariantT` and `ApplyYourself` deterministic functions of their
inputs, at 1408 points each (2 projectiles x 8 targets from H1 to Pb208 x 11 energies from 1 MeV
to 20 GeV x 8 phases). `-t`, cos(theta_cm), the primary's final energy, the recoil energy and
both direction vectors agree **bitwise** for G4HadronElastic, G4ChipsElasticModel and
G4NuclNuclDiffuseElastic, and to one ulp on `-t` for G4ElasticHadrNucleusHE; the tolerance is
1e-15. The CHIPS cross section is within 1e-16 over 832 points and its (-t)max and GetExchangeT
are bitwise. Statistically, 20,000 samples per point over 176 points: the worst moment and worst
histogram bin are 3.7 and 3.6 sigma. The framework: the overlap model choice over 200,000 draws
at 28 points agrees with Geant4 to 0.0016 and with the closed form to 0.0011; element selection
frequencies to 0.0025 and isotope frequencies to 0.0048.

**What is refused, by name.**

- `G4NuclNuclDiffuseElastic`'s **angle table** - `BuildAngleTable`, `SampleTableThetaCMS`,
  `SampleTableT`, `GetScatteringAngle`, the Bessel functions and the Legendre integrations. In
  11.1.1 none of it is reachable: `SampleInvariantT` has the `SampleTableT` call commented out,
  and `BuildAngleTable` is only called from `Initialise()`, which nothing in the source tree
  calls and which is not the `InitialiseModel` hook a physics list would use. So QBBC's ion
  elastic scattering IS screened Rutherford scattering truncated at the Coulomb grazing angle,
  and that is what is ported. 1500 lines that the oracle's own Geant4 never executes cannot be
  validated by any oracle. `P` for that reason and not for a gap.
- `G4HadronElasticProcess`'s **diffraction branch**. `fDiffraction` is null unless
  `SetDiffraction` is called, and only `G4ChargeExchangePhysics` calls it. `P`.
- `G4ChipsElasticModel`'s five other cross-section classes - `G4ChipsAntiBaryonElasticXS`,
  `G4ChipsPionPlus/MinusElasticXS`, `G4ChipsKaonPlus/MinusElasticXS`. No QBBC particle reaches
  them: QBBC gives pions `G4ElasticHadrNucleusHE` and kaons `G4HadronicBuilder::BuildElastic`.
  A pbar, pi or K handed to `chips_sample_invariant_t` sets `unsupported_pdg`.
- A **Z = 0 target** for the CHIPS proton class, which in Geant4 reaches
  `G4IonTable::GetIon(0, N, 0)` and has no ion. Refused rather than given a plausible mass.
- `G4AntiNuclElastic` is ported (P23c, V252). Its `SampleThetaCMS` and `SampleThetaLab` are not:
  nothing in a physics list calls them (`G4HadronElastic::ApplyYourself` calls `SampleInvariantT`).
- The **kaon0/anti_kaon0 -> kaon0S/kaon0L substitution** in `G4HadronicProcess::PostStepDoIt`.
  It needs the K0 species, which is P1's refused set; `fill_result` counts and reports a K0
  rather than substituting silently. No elastic model can produce one.
- The **`lastTH` latch** in both CHIPS classes - see `docs/RISK.md` V37.

**What the default energy-momentum check does: nothing.** `G4HadronElasticProcess::PostStepDoIt`
does not call `CheckResult` at all, and the source says why ("cannot be applied because is not
guranteed that recoil nucleus is created"). And `epReportLevel`, which gates
`CheckEnergyMomentumConservation`, is a `G4HadronicProcess` data member initialised to 0 and
changed only by `G4Hadronic_epReportLevel`, `G4HadronicEPTestMessenger` or an explicit setter -
none of which QBBC touches. There is no `G4HadronicParameters::GetEpReportLevel` in 11.1.1. So
QBBC's elastic scattering runs with **no** energy-momentum check; both are transcribed anyway,
returning a verdict instead of printing, so a test can assert on the arithmetic.

---

## 3. decay/ (6 headers) and the channel classes in particles/management/

QBBC registers `G4DecayPhysics`, which builds ONE `G4Decay` and attaches it to every particle
for which `IsApplicable` is true. Invisible for gamma / e± / p / alpha - all stable.

| Geant4 class | QBBC | | Where |
|---|---|---|---|
| G4Decay | y | **T** | `physics/decay/decay.cuh`, wired by P8 in `physics/stepper.cuh` (in flight for pi+-, pi0, K+-, mu+- and the neutron; at rest for pi+, K+, mu+ always and for the negatives under the stage switch) |
| G4DecayTable (`SelectADecayChannel`, `Insert`'s order) | y | **T** | `physics/decay/decay.cuh`, `physics/decay/decay_tables.hh` |
| G4DecayProducts (`Boost`) | y | **T** | `physics/decay/decay_products.cuh` |
| G4DynamicParticle (`Set4Momentum`, `SetMomentum`, `Get4Momentum`, the mass snap) | y | **T** | `physics/decay/decay_products.cuh`; and `Set4Momentum` again in `hadronic/capture/neutron_rad_capture.cuh`, where the `EnergyMRA2` branch that the decay path never reaches decides a capture residual's kinetic energy - see 2.1.5 |
| G4VDecayChannel (`IsOKWithParentMass`, `rangeMass`) | y | **P** | `physics/decay/decay_channels.cuh` - `DynamicalMass`'s Breit-Wigner resampling is refused; no daughter of any ported table has a width above 1e-3 of its mass *(P31: **V** - `dynamical_mass` transcribed draw for draw, and `G4PhaseSpaceDecayChannel::TwoBodyDecayIt`'s `withWidth` branch with it, reached by the eta_prime's rho0 gamma and omega gamma; the three- and many-body `withWidth` branches stay refused by name (`kDynamicalMassNotPorted`), no table reaching them. `test_decay`: the two channels' spectra and the decay chain's rho0/omega mass, 0.16 and 0.45 sigma - docs/RISK.md V279)* |
| G4PhaseSpaceDecayChannel (1-, 2-, 3- and N-body) | y | **T** | `physics/decay/decay_channels.cuh` |
| G4MuonDecayChannel | y | **T** | `physics/decay/decay_channels.cuh` - the plain channel is what `G4MuonPlus.cc`/`G4MuonMinus.cc` install |
| G4KL3DecayChannel (+ `DalitzDensity`) | y | **T** | `physics/decay/decay_channels.cuh` |
| G4DalitzDecayChannel | y | **T** | `physics/decay/decay_channels.cuh` - reached by 1.2% of pi0 decays, and a pi0 decays inside its first step wherever it is made (`beta*gamma*c*tau` is 4e-5 mm at 100 MeV) |
| G4NeutronBetaDecayChannel | y | **V** | `physics/decay/decay_channels.cuh`. The neutron HAS the process now and this channel is the only one in its table, so it is reachable in principle and unreachable in practice: 880 s of proper lifetime is 2.6e11 mm of decay length at 100 MeV against a 300 mm phantom. `V` and not `T` for that reason, which is a statement about the geometry rather than about the code. |
| G4MuonDecayChannelWithSpin | n | **-** | exists in 11.1.1; only `G4SpinDecayPhysics` installs it, and QBBC does not register that |
| G4MuonRadiativeDecayChannelWithSpin | n | **-** | same |
| G4PionRadiativeDecayChannel | n | **-** | in the release, in no table |
| G4TauLeptonicDecayChannel | n | **-** | tau is not transported; refused by PDG code |
| G4DecayWithSpin, G4UnknownDecay, G4PionDecayMakeSpin, G4VExtDecayer | n | **-** | QBBC registers none of them |
| G4DecayProcessType | y | **-** | an enum of process sub-types; `core/step_report.cuh` already reserves `fDecay` |
| the P23b tables: K0S, K0L, the seven anti-hyperons, the eta | y | **V** | `physics/decay/decay_tables.hh` - each from its own `G4*.cc`, read back off the running Geant4 (`decay_tables.csv`, `decay_dalitz.csv` for K0L's four KL3 modes) and compared exactly in `test_decay` with the spectra statistically. **V**; transported since P23a (2.1.17), where `test_strange_tracks` holds every decay of all sixteen strange species to charge, baryon number and energy - and the four anti-hyperons G4StoppingPhysics hands to Fritiof never decay at rest (`decay_at_rest_competitor`) |
| `G4HadronicBuilder::BuildDecayTableForBCHadrons` - the thirty b/c hadrons of `sBCHadrons`, etac, J/psi, Upsilon - and the sigma_c/sigma_b definitions' own tables | y | **V** | same file. One `G4PhaseSpaceDecayChannel` each at BR 1.0 - the builder's "dummy" channel, the definitions passing NULL - and lambda_b's and anti_lambda_b's are FOUR-body, the first real callers of `ManyBodyDecayIt`. Reached in QBBC because `EnableBCParticles` is set and FTFP's strings make c and b quarks (2e-4, 5e-5 per split); the twelve sigma_c/sigma_b are lifetime-0 tracks, not short-lived. docs/RISK.md V229 |
| G4KaonZero's table (K0, anti-K0 -> K0L or K0S, one-body) | y | **-** | refused by name - `decay_refusal_reason(311)`, `DecayStatus::kNoTable` at the decay. No generator emits an unmixed K0: Bertini's `makeDynamicParticle`, `G4KineticTrack` and `G4HadronicProcess` each mix it to K0S/K0L first |
| G4AntiNeutron's `G4NeutronBetaDecayChannel` | y | **V** | P23c: channel 98, e+ nu_e anti_proton, against `decay_tables.csv` and the 400,000-sample final states in `test_decay`; the anti-neutron is a track (the neutral group kernel) and `kAntiNeutronSecondary` is unreachable. Before P23c: refused by name, P23c's (the anti-light ions). A daughter of the anti-lambda, anti-sigma+ and anti-sigma-, so it is reached the moment P23a transports them: `kNoTable` if one is asked to decay, and - since it has no `ParticleType` - booked as `HadronicRefusal::kDecayChannel` by `emit_decay_products` when a parent's decay makes one. *(P23a: it IS reached - 1,006 anti-neutron daughters in `test_strange_tracks`'s 8,181 strange decays - and is booked under its own name, `kAntiNeutronSecondary`, with its kinetic energy, from a decay or a model)* |
| G4EtaPrime's table | y | **-** | refused by name: its rho0 gamma and omega gamma channels take `G4PhaseSpaceDecayChannel` into `DynamicalMass`, which is the one `G4VDecayChannel` arm not ported. Reached as the Upsilon's daughter and out of FTFP's strings; booked like the anti-neutron. The eta, the D mesons and every other b/c daughter without a `ParticleType` are booked the same way until P23a gives them rows. *(P23a gave the strange species rows and left the b/c ones without: a b/c daughter or secondary is `kBcHadronSecondary` by name, the eta and the eta' stay in the generic rows)* *(P31: **V** - channels 99-103 in Insert order (0.429, 0.291, 0.222, 0.0275, 0.022), exact against `decay_tables.csv`; the eta and the eta' are tracks (2.1.18) - docs/RISK.md V279)* |
| G4ShortLivedConstructor's rho0 and omega, and what 11.1.1 does with one an eta_prime makes | y | **V** | P31: `decay_tables.hh` rows (775.26 / 149.1 MeV, pi+ pi-; 782.65 / 8.49 MeV, three channels) flagged `short_lived`, exact against `decay_tables.csv`. In Geant4 each is an ordinary G4Track with Transportation and G4Decay, carrying the DynamicalMass its parent drew, decayed at its first (DBL_MIN) step; the port does that decay in `decay::resolve_short_lived` at the parent's decay point, without a track - named in docs/RISK.md V280. `test_decay` section 10 against `decay_chain.csv` (G4Decay's body on 1,000,000 of each parent, short-lived daughters decayed): fractions, multiplicities, rest-frame spectra and the daughter's dynamic mass |

Species with a transcribed table: pi+, pi-, pi0, mu+, mu-, K+, K-, neutron, **and since P10c the
seven hyperons** - lambda, sigma+, sigma0, sigma-, xi0, xi-, omega-. The refused set is K0L, K0S,
K0, the ANTI-hyperons and the tau - each refused by PDG code with a message that names it, never
treated as stable.

**Why a package that transports no hyperon has hyperon decay tables.** The caller is not the
stepper; it is `G4IntraNucleiCascader::decayTrappedParticle` (section 2.1.12), which decays a
hyperon the Bertini cascade has trapped below the nuclear potential, INSIDE the nucleus, and puts
the daughters back on the cascade stack. Without these rows that path was refused, and the refusal
was not a corner: it dropped 18% of the events of a 500 MeV K- on iron and 47% of a 1 GeV lambda
on lead, with the survivors a visibly different physical sample (docs/RISK.md V135). All eleven
channels are `G4PhaseSpaceDecayChannel` with two daughters, so the extension added eleven rows of
data and no sampler; every row is read from the species' own `G4*.cc` and dumped by
`ref/dump/dump_decay.cc`, whose `kSpecies` array now has fifteen entries, so each new row is an
oracle row and gets the same comparisons - table, channel order, branching ratio, select-a-channel
histogram, spectra and closure - that the original eight get.

The anti-hyperons stay refused and the asymmetry is deliberate: `G4InuclParticleNames` has no
anti-hyperon type code at all, so nothing in this port can produce one, trap one, or ask for its
decay. Tabulating them would be adding physics no caller can reach.

*(P23b: they are tabulated now, and the reason above had expired - FTFP's string fragmentation
emits anti-hyperons, K0S and K0L, and FTFP is wired. Since P23b the transcribed set is also K0S
(2 channels), K0L (6, four of them G4KL3DecayChannel with K0L's own form factors), the seven
anti-hyperons, the thirty b/c hadrons of `G4HadParticles::sBCHadrons` with etac, J/psi and Upsilon
- whose tables are not in their definitions but in `G4HadronicBuilder::BuildDecayTableForBCHadrons`,
which QBBC reaches - the twelve charmed and bottom sigmas, and the eta: 70 tables, 98 channels,
all exact against `decay_tables.csv`, lambda_b's the first real four-body one. What stays refused
by name is K0/anti-K0 and the eta' (the anti-neutron's table is P23c's, channel 98) (its rho0 and omega daughters need
`DynamicalMass`). And four anti-hyperons are pre-empted at rest: G4StoppingPhysics puts
G4HadronicAbsorptionFritiof first on the anti-lambda, anti-sigma0, anti-sigma+ and anti-xi0 with
an at-rest length of 0, which `decay_at_rest_competitor` now names. docs/RISK.md V229.)*

The at-rest branch is `V` in a narrower sense than the rest, and it is worth stating: measured
(`ref/oracle/decay_atrest.csv`), `G4HadronicAbsorptionBertini` on pi-/K- and `G4MuonMinusCapture`
on mu- all offer an at-rest interaction length of exactly 0.0, so G4Decay's at-rest branch never
runs for any negative species. It is reachable for pi+, K+, mu+, pi0 and the neutron only. The
muon's bound decay lives inside `G4MuonMinusBoundDecay` with its own K-shell Michel sampler and
belongs to P12, not here. `decay_at_rest_competitor` names the species so a wiring package
cannot forget silently.

Wiring (P8) HAS DELIVERED the three things this paragraph asked for, and section 2.1.5 says how:
a `ParticleType` for each PDG code (`pdg_code` / `particle_type_of_pdg` /
`particle_type_of_nucleus` in `core/particle.cuh`), the process in the stepper's post-step and
at-rest paths, and the competition - which turned out to be a stage SWITCH rather than a race,
because Geant4's own answer depends on whether the at-rest captures are inactivated.

**That moment has arrived.** pi±, K±, mu±, the triton and the neutron all have stepping kernels
now and all five are unstable (`ref/oracle/species_tables.csv` carries each one's lifetime and
`stable` flag; `species_processes.csv` shows the `Decay` process on each). In this port they
stop and stay stopped. It is loud rather than silent - `QBBC.hh`'s banner says "no decay" for
every species it lists, and the `ProcessId::fDecay` slot has been reserved since before any of
them was transported - but it is a real difference from Geant4 for any run that stops one of
them, and it is the largest of the gaps P1 leaves behind. P4 is the package; P8 wires it.

---

## 4. Four discrepancies this inventory found

### 4.1 Pair production above 30 GeV

`gamma_processes.cuh`'s `pair_xs_per_atom` is a line-for-line transcription of
`G4PairProductionRelModel::ComputeParametrizedXSectionPerAtom` - the same twelve coefficients,
the same 1.5 MeV floor and `(E - 2mc^2)^2` scaling. It was *labelled* `G4BetheHeitlerModel`,
which is where those coefficients also appear, and that mislabelling hid the real boundary:

```cpp
fParametrizedXSectionThreshold = 30.0*CLHEP::GeV;   // G4PairProductionRelModel.cc:122
...
if ( gammaEnergy < fParametrizedXSectionThreshold) {
  crossSection = ComputeParametrizedXSectionPerAtom(gammaEnergy, Z);
} else {
  crossSection = ComputeXSectionPerAtom(gammaEnergy, Z);   // numerical DCS integration + LPM
```

Below 30 GeV the port and Geant4 evaluate the same expression. **Above 30 GeV the port keeps
extrapolating the fit while Geant4 integrates the differential cross section with LPM
suppression.** Geant4's own comment puts the fit's validity at 100 GeV and warns it diverges
above 80-90 GeV, so the error is small at 30 GeV and grows from there. The *final state* above
that energy is already correct - `em/pair_production.cuh` transcribes the real
`G4PairProductionRelModel` sampler, LPM and all. It is only the rate.

The comments in `gamma_processes.cuh` now name the right class and record the boundary.

**P26: the rate above 30 GeV is Geant4's where Geant4 reads it.** `em::pair_xs_per_atom_rel`
(`em/pair_production.cuh`) is `ComputeCrossSectionPerAtom` over the whole range - the
parameterisation below 30 GeV, `ComputeXSectionPerAtom` above (two sub-intervals of 8-point
Gauss-Legendre, `ComputeRelDXSectionPerAtom` with LPM above 100 GeV, `gXSecFactor*Z*(Z + eta)`,
Z^(1/3) from `G4Pow::Z13`). Conversion's lambda vector and the general process's zone-3 tables
are built from it, and `tests/test_gamma_general_tables.cu` holds them to the running Geant4's
stored tables to 6e-16 at every node to 100 TeV, where the parameterisation was off by up to a
factor 2.28 (docs/RISK.md V246). `step_gamma`'s choice of the element
is the model's own table since V1051; the models' path (`G4GPU_GAMMA_GENERAL_TABLES=0`) keeps the
parameterised total.

**And the sampler's LPM functions are the bremsstrahlung model's.** The final state above
100 GeV calls `pair_lpm_functions`, which takes `lpm_gs_phis` - `G4eBremsstrahlungRelModel`'s
G(s) and phi(s), with coefficients rounded to six digits (0.415827 for 0.415827397755, -0.160723
for -0.16072300849123999, 0.011905 for 0.01190476, 0.023065 for 0.0230655) and evaluated
directly - where `G4PairProductionRelModel::GetLPMFunctions` interpolates its own table of them
at ds = 0.01. The pair model's own are `pair_get_lpm_functions` since P26 for the rate, and since P52 for the
sampler too: the other function is deleted (docs/RISK.md V1044).

### 4.2 The alpha's fluctuation model - found here, now fixed

`G4EmBuilder::ConstructIonEmPhysics` splits the light nuclei two ways, and the split is not
a function of charge or mass:

```cpp
part = G4Deuteron::Deuteron();  ph->RegisterProcess(new G4hIonisation(),   part);
part = G4Triton::Triton();      ph->RegisterProcess(new G4hIonisation(),   part);
part = G4Alpha::Alpha();        ph->RegisterProcess(new G4ionIonisation(), part);
part = G4He3::He3();            ph->RegisterProcess(new G4ionIonisation(), part);
```

`G4ionIonisation` calls `SetFluctModel(G4EmStandUtil::ModelOfFluctuations(true))`, and that
factory returns **`G4IonFluctuations`**, not `G4UrbanFluctuation` (V929: `G4EmStandardPhysics` sets
`fUrbanFluctuation`; this table named the universal model for e-, protons and the rest until then, and the port
had it). `G4hIonisation` passes
`(pname == "GenericIon" || pname == "alpha")` and so reaches the same answer for an alpha by a
second route; `G4MuIonisation` passes `true` for its low-energy model only.

| species | Geant4's model | this port, before | now |
|---|---|---|---|
| e-, e+ | G4UrbanFluctuation | Universal - wrong | Urban (V929) |
| proton, pi±, K±, pbar | G4UrbanFluctuation | Universal - wrong | Urban (V929) |
| deuteron, triton | G4UrbanFluctuation | not transported | Urban (V929) |
| **alpha, He3, GenericIon** | **G4IonFluctuations** | **Universal - wrong** | **Ion** |
| mu± up to 200 keV | G4IonFluctuations; for a mu- it always defers to its G4UniversalFluctuation | not transported | as Geant4 (V929) |
| mu± above | G4UrbanFluctuation | not transported | Urban (V929) |

The two models share a mean by construction, so the alpha B1 comparison in `RESULT.md` was
right with either and the error lived entirely in the width of the straggling - the one thing
a single scoring volume structurally cannot see.

**What the model is.** Above `10 MeV x charge x mass/m_p` (79.45 MeV for an alpha) the ion is
fast enough that its charge state is fixed and G4IonFluctuations defers to
G4UniversalFluctuation. Below it, a variance is computed in closed form and sampled - Gaussian
by rejection above `meanLoss/sigma = 2`, Gamma between 0.1 and 2, uniform below. The variance
is Bohr's, times two empirical corrections: Q. Yang et al., NIM B61 (1991) 149-155 for the
straggling a fluctuating charge state adds (96 elements x 4 coefficients, extracted by
`tools/extract_yang.sh`), and H. Geissel et al., NIM B195 (2002) 3 for the Fermi-gas factor.

**Two things it needed that the port did not have:**

- `Material::state`. Yang's second term reads a different parameter row and divides the reduced
  energy differently for a gas, and Geant4 asks `kStateGas == GetState()` rather than looking at
  the density. The state is now carried on the material and checked against Geant4's own for
  every material in the oracle.
- `G4Pow::powA`. Not `std::pow`: like `A13` before it, it is a third-order expansion about a
  tabulated point, and the difference is ~1e-7 relative - a thousand times the tolerance this
  is checked at. `logX`, `logBase` and `expA` are transcribed in `data/g4pow.hh`.

**Result**: `tests/test_ion_fluctuation.cu`, 2,058 dispersion points across 7 materials, alpha
and proton, gas and condensed, Yang-active and not, agreeing with
`G4IonFluctuations::Dispersion` to **6.3e-16**. Plus the Vavilov handover to 0, the gas flag
for every material, and the sampled mean in all three sampling branches.

### 4.3 The reference is a table, not a model

Less a discrepancy between this port and Geant4 than between two readings of what "Geant4"
means. `G4VEnergyLossProcess` never evaluates a stopping-power model during transport. At
initialisation it builds a dE/dx vector on a log grid - `MinKinEnergy` 100 eV to `MaxKinEnergy`
100 TeV, `NumberOfBinsPerDecade` 7, so 85 points - splines it (`G4LossTableBuilder::splineFlag`
defaults to true), and integrates that for a range: seed `2*E0/dedx0`, then 100 midpoint
sub-steps per bin against the spline.

This port evaluated the models exactly, on 256 points from 1 keV, with 16 trapezoids. Finer
physics, and a different table from the one Geant4 transports on.

Rebuilt on Geant4's grid, with Geant4's spline and Geant4's integration:

| | before | after |
|---|--:|--:|
| proton dE/dx, 1-10 keV | 0.407% | **0.000%** |
| proton range, 0.1-2 MeV | 0.167% | **0.018%** |
| mu- range, 1-10 keV | 52.5% | **0.836%** |
| GenericIon range, 1-10 keV | 3.43% | **0.001%** |
| **Bragg peak R80 vs Geant4** | **-0.232 mm** | **-0.014 mm** |
| plateau dose | +0.324% | **+0.052%** |

The zeros are not rounding: on the same grid this port evaluates the same models at the same
points, so away from a model boundary the two tables are the same table.

This was `RISK.md` V5, open for months behind a long and entirely correct list of physics it
had been ruled out to be. It was found by adding muons - a 1 keV table floor is invisible for a
proton and is most of a muon's range, so the same defect that cost the proton 0.3% cost the
muon 52%. Widening the species set was a better debugging tool for the proton than any further
work on the proton.

**The e+- table was the last place this rule had not been applied, and it cost 54% of a 1 GeV
electron's dose.** It was 128 linear bins of RANGE alone - no dE/dx vector, no inverse-range
vector, the inverse done by binary search and a log-linear interpolation - from 1 keV to
100 MeV, returning the last bin above the ceiling. `RISK.md` V64 is what that was worth and V77
is what rebuilding it on Geant4's grid found underneath. The same table on the same 85 nodes:

| | before | after |
|---|--:|--:|
| e- range, 1 GeV to 100 TeV | clamped to the 100 MeV value | **3e-9** |
| e- dE/dx at the nodes, above 1 MeV | no dE/dx table existed | **exact** |
| e- range, 0.1-1 keV (nodes) | below the table | **0.0022%** |
| e+ range, 1-10 MeV | the ELECTRON's range | **exact** |
| **B1, 1 GeV electron beam vs Geant4** | **-53.96%** | see docs/B1_SWEEP.md |

The widening that found it was not a species this time but an ENERGY: eleven of the sweep's
twelve beams agreed, and the twelfth was the only one that had ever asked the table a question
above 100 MeV.

---

### 4.4 ...except where it is a model, and the condition is a species name

4.3's rule has held everywhere it has been applied, which is why the place it inverts is worth
its own section rather than a footnote on the row. `G4VMscModel::GetTransportMeanFreePath`
reads a `G4PhysicsVector` when one exists and evaluates `CrossSectionPerVolume` when it does
not, and the one line that decides is `G4VMscModel::GetParticleChangeForMSC`
(G4VMscModel.cc:94):

```
    if(p->GetParticleName() != "GenericIon" &&
       (p->GetPDGMass() < CLHEP::GeV || ForceBuildTableFlag()) ) { ...build xSectionTable... }
```

`SetForceBuildTable` is called nowhere in 11.1.1 - `grep -rn "SetForceBuildTable" source/`
finds its declaration, its definition and the flag it sets, and no caller - so the flag is
always false. Every species `G4UrbanMscModel` serves therefore fails the test: **GenericIon by
name**, and alpha (3727.4 MeV), He3 and triton (2808), deuteron (1875.6) **by mass**. e-, e+,
the muons and the singly charged hadrons pass it and do read a table.

So `em/urban_msc.cuh` has both: `UrbanTable`'s 240-bin log grid for the lepton, because Geant4
builds one, and `urban_heavy_lambda`'s direct evaluation for the ion, because Geant4 does not.
Giving the ion the table would have been a discrepancy dressed up as an optimisation - wrong by
its interpolation error rather than right by its physics - and giving the LEPTON the direct
evaluation would be 4.3's defect over again. The rule is not "tabulate" or "evaluate"; it is
"do what the reference does", and the reference is allowed to do both.

---

---

## 5. Totals

| tree | headers | ported | in QBBC's chain and not ported |
|---|--:|--:|---|
| electromagnetic | 568 | 35 T/V + 9 P | atomic deexcitation (6), G4SynchrotronRadiation, G4EmExtraPhysics' 11 EM classes. **G4CoulombScattering and G4eCoulombScatteringModel are now V/P** (`em/coulomb_scattering.cuh`); what they still need is a stepper hook, not physics. `G4hCoulombScatteringModel` and `G4IonCoulombScatteringModel` came off this list because nothing in 11.1.1 reaches them - see their rows in 1.1. |
| hadronic | 1235 | 3 (1 partial) | effectively all of it |
| decay | 6 | 1 V (`G4Decay`) + 9 V/P channel and product classes from `particles/management` | wiring only: no species carries the process in `stepper.cuh` yet (P8) |
