# B1 sweep: four species, three energies, the port against Geant4 11.1.1

Run on 2026-09-11 from main at `8597c5a` (Phase 2 of the hadronic port complete except the two
items named at the end) with `tools/b1_sweep.ps1`. Example B1's geometry - a 20 x 20 x 30 cm water
envelope, the tissue cone, the bone trapezoid at z = +7 cm that is the scoring volume - and its
gun on the -z face. Twelve beams, three runs each:

- **port**: this port's `examples/B1/exampleB1.exe`, on an NVIDIA GeForce RTX 3070.
- **G4 EM-only**: the real Geant4 11.1.1, QBBC, with ONLY what the port still lacks inactivated:
  the inelastic processes (`protonInelastic`, `alphaInelastic`, `ionInelastic`), the hadron
  radiative processes `hBrems`/`hPairProd`, `photonNuclear`/`electronNuclear`/`positronNuclear`,
  and `ionElastic` for the recoil nuclei. Elastic, capture, decay and single Coulomb scattering
  are active on both sides. This is the like-for-like column. Serial run manager, one thread of
  an Intel i9-10850K.
- **G4 QBBC**: the same Geant4 as QBBC ships, nothing inactivated. Its distance from the EM-only
  column is what the physics the port does not have yet is worth for that beam.

The photon like-for-like runs switch the gamma general process off before initialisation, because
`photonNuclear` lives inside it and cannot be inactivated alone; the QBBC column keeps it on, so
the two Geant4 photon columns bracket that switch as well. `/particle/process/dump` for every
Geant4 run is in the sweep's `dumps.txt`; the process lists are what ran, not what was intended.

Doses are the cumulated dose in the trapezoid for the whole run, in Gy, with B1's printed rms,
which is the standard error. Event counts were chosen so that the statistical error is at or
under 0.2% for every row except the 20 MeV electron (0.9%). "loop" is each side's own
event-loop time: the port's host clock over primary generation and every batch, Geant4's
`G4Timer` from `InitializeEventLoop` to `TerminateEventLoop`. "wall" is the whole process,
start-up and table building included. No other process used the GPU or more than one CPU core
while the Geant4 runs were timed, except four ten-second diagnostic runs of the port during the
210 MeV proton beam.

## The table

| beam | events | port (Gy) | G4 EM-only (Gy) | diff | sigma | G4 QBBC (Gy) | QBBC vs EM-only | port loop | G4 EM loop | ratio | port wall | G4 EM wall |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| gamma 1 MeV | 2,000,000 | 1.2724E-008 ± 2.6E-011 | 1.2745E-008 ± 2.6E-011 | -0.16% | -0.6 | 1.2752E-008 | +0.05% | 959 ms | 20,692 ms | 22x | 3,791 ms | 21,827 ms |
| gamma 6 MeV | 2,000,000 | 8.5170E-008 ± 1.7E-010 | 8.5615E-008 ± 1.7E-010 | -0.52% | -1.8 | 8.5640E-008 | +0.03% | 1,211 ms | 31,745 ms | 26x | 2,749 ms | 32,746 ms |
| gamma 100 MeV | 1,000,000 | 5.4649E-007 ± 1.1E-009 | 5.4796E-007 ± 1.1E-009 | -0.27% | -1.0 | 5.4903E-007 | +0.20% | 1,945 ms | 63,376 ms | 33x | 3,493 ms | 64,362 ms |
| e- 20 MeV | 500,000 | 4.6289E-009 ± 4.0E-011 | 4.5247E-009 ± 4.0E-011 | +2.30% | 1.8 | 4.6343E-009 | +2.42% | 821 ms | 24,208 ms | 29x | 2,349 ms | 25,190 ms |
| e- 100 MeV | 300,000 | 3.3107E-007 ± 6.0E-010 | 3.3204E-007 ± 6.0E-010 | -0.29% | -1.1 | 3.3342E-007 | +0.41% | 1,577 ms | 46,893 ms | 30x | 3,096 ms | 47,868 ms |
| **e- 1000 MeV** | 100,000 | 1.1062E-007 ± 3.5E-010 | 2.4027E-007 ± 7.6E-010 | **-53.96%** | **-154.9** | 2.3919E-007 | -0.45% | 626 ms | 24,529 ms | 39x | 2,159 ms | 25,493 ms |
| proton 210 MeV | 500,000 | 3.0061E-006 ± 3.2E-009 | 3.0072E-006 ± 3.2E-009 | -0.04% | -0.2 | 2.5015E-006 | -16.82% | 2,345 ms | 24,677 ms | 11x | 3,892 ms | 25,651 ms |
| proton 400 MeV | 300,000 | 5.9549E-007 ± 8.8E-010 | 5.9691E-007 ± 8.8E-010 | -0.24% | -1.1 | 6.5863E-007 | +10.34% | 1,142 ms | 16,341 ms | 14x | 2,678 ms | 17,318 ms |
| proton 1000 MeV | 200,000 | 2.6281E-007 ± 4.9E-010 | 2.6217E-007 ± 4.9E-010 | +0.24% | 0.9 | 3.9165E-007 | +49.39% | 822 ms | 11,510 ms | 14x | 2,334 ms | 12,482 ms |
| alpha 840 MeV | 300,000 | 7.3833E-006 ± 1.0E-008 | 7.3867E-006 ± 1.0E-008 | -0.05% | -0.2 | 4.9323E-006 | -33.23% | 2,218 ms | 33,778 ms | 15x | 3,746 ms | 34,747 ms |
| alpha 1600 MeV | 200,000 | 1.5483E-006 ± 2.6E-009 | 1.5522E-006 ± 2.6E-009 | -0.25% | -1.1 | 1.5233E-006 | -1.86% | 1,994 ms | 37,426 ms | 19x | 3,530 ms | 38,391 ms |
| alpha 4000 MeV | 100,000 | 5.1270E-007 ± 1.2E-009 | 5.1150E-007 ± 1.2E-009 | +0.23% | 0.7 | 6.6342E-007 | +29.70% | 1,230 ms | 19,535 ms | 16x | 2,768 ms | 20,500 ms |

"sigma" is the difference over the quadrature sum of the two errors. The raw rows are in
`docs/B1_SWEEP.csv`.

## What the table says

**Eleven rows agree with Geant4 within statistics.** Nine are inside 1.1 sigma; the 6 MeV
photon (-0.52%, 1.8 sigma) and the 20 MeV electron (+2.3%, 1.8 sigma) are single samples at the
edge, and the electron row's two Geant4 columns differ from each other by the same 2.4% - at 0.9%
per run that row is noise, not a bias. The 6 MeV photon row is the port's standing B1 figure
(85.1695 nGy, the gate's 425.847 pGy per 10,000 events) against a fresh Geant4 seed; both Geant4
columns today sit 0.2% above the gate's stored reference from the same configuration, which is
the seed-to-seed spread README records. Every proton and alpha row - including the two Bragg-peak
rows at 210 MeV and 840 MeV, the most range-sensitive kind - is inside 0.25% and 1.1 sigma, with
`hadElastic`, `CoulombScat`, decay and the recoil ions all acting on both sides.

**One row is a defect, and it is not a hadronic one.** At 1 GeV the port deposits 46% of
Geant4's dose. Four diagnostic runs at 150, 300, 600 and 1000 MeV give 110.6, 110.8, 110.7 and
110.6 nGy per 100,000 electrons - identical to the 100 MeV row's 110.4 - while Geant4 rises to
240. The port transports every electron above 100 MeV as a 100 MeV electron: the e+- dE/dx,
range and inverse-range table in `src/physics/em/electron_processes.cuh` is built from 1 keV to
100 MeV, `range()` clamps a higher energy to its last bin and `energy_from_range()` returns the
table's ceiling, so after one step the excess is gone, deposited nowhere. Geant4's tables run to
100 TeV. A 2,000,000-event 6 MeV gamma gate could never see it; the first beam that could, did.
RISK V64; the fix (tables on Geant4's grid, `G4eBremsstrahlungRelModel` above 1 GeV,
`G4WentzelVIModel` for e+- above 100 MeV) is package P14c. Until it lands, the port is not to be
used for electrons or positrons above 100 MeV.

**What the missing physics is worth.** The QBBC column against EM-only: photons within 0.2%
(photonuclear), electrons within 0.4% (electro-nuclear and Coulomb recoils), and the hadrons
where the inelastic processes live: -16.8% for the stopping 210 MeV proton, +10.3% at 400 MeV,
+49% at 1 GeV, -33% for the stopping 840 MeV alpha, -1.9% at 1.6 GeV, +30% at 4 GeV. The sign
flips with whether the primary stops in the trapezoid (inelastic removes protons before the
peak) or crosses it (fragments and secondaries deposit more than the primary alone). These are
the numbers Phase 3 - Binary cascade, Bertini, FTFP - is judged against.

**Timing.** The port's event loop is 11 to 39 times Geant4's EM-only loop, and the ratio grows
with energy because Geant4's per-event cost grows with the number of steps while the port's
per-iteration cost is set by how many tracks are live. The wall-clock ratio is 6 to 18x: the
port spends 1.5 to 2.5 s per run on start-up, table building and upload that a 2,000,000-event
run amortises and a 100,000-event run does not. Neither number is a speedup claim against QBBC:
the port is not yet doing the inelastic work, and a comparison against physics you did not
implement is not a comparison (RESULT.md says this at length). The like-for-like column is the
one to quote, and it says: same answer, one GPU against one core, 11 to 39 times sooner.

## Caveats

- Alpha, He3 and the recoil ions are still scattered with WentzelVI where Geant4 uses Urban
  (RISK V63: the Urban ion branch is transcribed and matches Geant4, but enabling it crashes the
  compiler until the transport translation unit is split). The alpha rows above carry that
  substitution and agree within 0.25% regardless.
  **Both halves of that caveat ended the same day** — P8e split the unit and `kUrbanIonMscWired`
  is true (RISK V65, V66). The rows above were taken before it and are left as they were taken;
  what the substitution was worth on the stage-1 alpha is +0.023%, well inside the 0.25%.
- The electron path lacks Urban's `extremesmallstep` branch (RISK V62), left off pending a
  measurement of what it does to the gamma gate; the photon and low-energy electron rows above
  carry that too. **The measurement was taken by P8e and the branch is on** (RISK V66): it moves
  the 2,000,000-event gamma gate by 0.0004 pGy on the mean of five seeds, so these rows stand.
  (Those five seeds shared their showers, V1122.)
- e+- above 100 MeV are scattered by Urban where Geant4 uses WentzelVI, with a transport mean
  free path clamped at 100 MeV (RISK V83: the model and its table are transcribed and oracled,
  and `transport_run.cu` does not survive ptxas with the branch instantiated - V63 again). The
  1 GeV electron row carries that substitution and is 1.67% low; that is the leading candidate
  for the residual rather than a proven attribution.
- The `e- 20 MeV` row deposits only through bremsstrahlung photons (the electron's own range is
  10 cm and the trapezoid starts 19 cm in), so it tests the radiative chain at 0.9% statistics.
- Geant4 was single-threaded by choice: the timing is one core against one GPU, and the EM-only
  loop time is the honest denominator.

---

## The electron rows again, after P14c (2026-09-11)

The 1 GeV electron row above is what the sweep was run to find: docs/RISK.md V64, an e+- range
table that stopped at 100 MeV and clamped, so every electron above it was transported as a
100 MeV electron. P14c rebuilt those tables on Geant4's own grid - 100 eV to 100 TeV, 7 bins per
decade, one per species, `G4LossTableBuilder`'s spline and integration - dispatched
`G4eBremsstrahlungRelModel` above 1 GeV with `G4EmModelManager`'s continuity factor across the
boundary, and fixed a collision/radiative split that was discarding part of every electron's
continuous loss (V82). The three electron beams and the 6 MeV photon gate were re-run from
`phys/electron_hi` with the same script, the same event counts and the same inactivation list.

| beam | events | port before | port after | G4 EM-only | diff before | diff after | sigma before | sigma after |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| gamma 6 MeV | 2,000,000 | 8.5170E-008 | 8.5189E-008 | 8.5615E-008 | -0.52% | -0.50% | -1.8 | -1.7 |
| e- 20 MeV | 500,000 | 4.6289E-009 | 4.6259E-009 | 4.5247E-009 | +2.30% | +2.24% | 1.8 | 1.8 |
| e- 100 MeV | 300,000 | 3.3107E-007 | 3.3174E-007 | 3.3204E-007 | -0.29% | -0.09% | -1.1 | -0.4 |
| **e- 1000 MeV** | 100,000 | 1.1062E-007 | **2.3626E-007** | 2.4027E-007 | **-53.96%** | **-1.67%** | **-154.9** | **-3.7** |

The Geant4 columns are a fresh run of the same configuration rather than the numbers copied
down: the EM-only 1 GeV electron and 6 MeV photon read 2.4027E-007 and 8.5615E-008 today
against 2.4027E-007 and 8.5615E-008 in the table above - the same to the five digits this table
prints, because `ref/run/runb1.bat` seeds Geant4. The reference has not moved under the port.

**The 1 GeV row went from -54% to -1.7%, and the residual has a name.** What is not in this
build is `G4WentzelVIModel` for e+- above 100 MeV: it is transcribed, its transport mean free
path table is compared against Geant4's at 5.1e-16, its dispatch is written - and
`src/host/transport_run.cu` does not survive ptxas with it instantiated, which is docs/RISK.md
V63's wall on the other stepper and V81/V83 here. So an electron above 100 MeV is stepped by
`G4UrbanMscModel` with a transport mean free path clamped at 100 MeV, which is a substitution in
the step length and the deflection of exactly the part of the track this row is sensitive to:
the trapezoid is 6 cm of bone 19 cm inside a 20 x 20 x 30 cm water envelope, so how far
sideways a 1 GeV electron's shower spreads on the way in is most of the answer. That is the
leading candidate for the -1.67% and it is NOT proven to be all of it: the discrete rates are
drawn from the models rather than from `G4VEnergyLossProcess`'s lambda tables and its integral
approach (V78), and Urban's `extremesmallstep` branch is off on the lepton path (V62). The way
to separate them is to re-take this row with the switch flipped, which is what P8e's split of
the transport translation unit makes possible.

**The 6 MeV photon gate did not move.** 8.5170E-008 to 8.5189E-008 Gy over 2,000,000 events, or
425.847 to 425.946 pGy per 10,000 - +0.023%, against a per-run standard error of 0.87 pGy, so
0.11 sigma. It is not zero and it should not be: V82's fix deposits the sub-cut radiative share
of the continuous loss that was being discarded, which is +5.3e-5 of a 1 MeV electron's energy,
and the range table under the gate's few-MeV secondaries changed from 128 linear bins to
Geant4's 85-node spline. Both move the dose up, and the size is what the arithmetic says.

**The 100 MeV electron row improved without being the target**: -0.29% to -0.09%, 1.1 to 0.4
sigma. 100 MeV is the last energy the old table covered without clamping, so what changed there
is the table's construction - spline against linear interpolation, and an inverse-range vector
where there had been a binary search - rather than its ceiling. The 20 MeV row is unchanged
within its 0.9% statistics.

---

## The electron rows a third time, after P14d (2026-09-12)

P14c's section above ends "the way to separate them is to re-take this row with the switch
flipped, which is what P8e's split of the transport translation unit makes possible." P14d
flipped it: `em::kWentzelLeptonMscWired` is `true`, so an e+- above `G4EmParameters::
MscEnergyLimit()` = 100 MeV is stepped by `G4WentzelVIModel` and one below it by
`G4UrbanMscModel`, which is what `G4EmStandardPhysics::ConstructProcess` builds. docs/RISK.md
V95 has the compile, the kernel and the two inversions; this is the dose.

P14d carries TWO changes to the lepton path and the rows are taken after each, because they are
not the same kind of change: the msc switch touches only e+- above 100 MeV, and the continuous
loss (RISK V96, `G4VEnergyLossProcess::AlongStepDoIt`'s `length*dE/dx` in front of the range
inversion) touches every electron step in every run.

| beam | events | main | + WentzelVI | **+ linear loss (ships)** | G4 EM-only | sigma: main / wv / ships |
|---|--:|--:|--:|--:|--:|--:|
| gamma 6 MeV | 2,000,000 | 8.5189E-008 | 8.5189E-008 | **8.5172E-008** | 8.5615E-008 | -1.7 / -1.7 / **-1.8** |
| e- 100 MeV | 300,000 | 3.3174E-007 | 3.3174E-007 | **3.3132E-007** | 3.3204E-007 | -0.4 / -0.4 / **-0.8** |
| **e- 1000 MeV** | 100,000 | 2.3626E-007 | 2.3720E-007 | **2.3713E-007** | 2.4027E-007 | **-3.7 / -2.9 / -2.9** |

The first two rows are IDENTICAL ACROSS THE MSC SWITCH - not merely consistent: every digit the
run prints, and 25,993,577 track-steps either way for the gamma gate.
`G4RegionModels::SelectIndex` tests `e <= lowKineticEnergy[idx]`, so 100 MeV belongs to Urban and
`step_lepton`'s branch is a strict `>`; a 6 MeV photon makes no secondary above 100 MeV and a
100 MeV electron beam starts exactly at the boundary. A branch that draws no uniform cannot move
a seeded run. They are NOT identical across the loss change, and could not be: -0.017% on the
gamma gate (RISK V96's five-seed table, which is where that one is resolved) and -0.13% on the
100 MeV electron, whose own run-to-run error is 0.18%.

**The 100,000-event 1 GeV row is not precise enough to carry the finding, and the reason is the
reference.** Both sides re-taken at 1,000,000 events:

| 1 GeV e-, dose per 10,000 events | | vs Geant4 (1M) |
|---|--:|--:|
| port, main | 23,734.2 ± 24.06 pGy | -0.532%, -3.74 σ |
| port, + WentzelVI | 23,782.0 ± 23.97 pGy | -0.332%, -2.33 σ |
| **port, + linear loss (ships)** | **23,767.8 ± 23.95 pGy** | **-0.391%, -2.75 σ** |
| Geant4 11.1.1 EM-only, 1,000,000 events | 23,861.2 ± 24.04 pGy | — |
| *Geant4 11.1.1 EM-only, 100,000 events (the table above)* | *24,027.3 ± 76.2 pGy* | |

and the **100 MeV** row at the same statistics: port **11,069.6 ± 10.98** pGy against Geant4's
**11,092.3 ± 10.98** — **-0.205%, -1.46 σ**, where its own 300,000-event row reads -0.22% and
-0.8 σ.

Geant4's two samples of its own 1 GeV configuration differ by -0.69%, which is 2.3 σ of the
100,000-event run's quoted rms on a pair that shares its first 100,000 events. The dose a 1 GeV
electron puts in a 6 cm trapezoid 19 cm inside the envelope is heavy-tailed, so that rms
converges slowly. **Part of the -1.67% recorded above was the reference and not the port**, and
this row wants 1,000,000 events on both sides.

**What the msc switch was worth: +47.8 pGy, +0.201% of the row, -0.53% to -0.33%.** A fifth of
the deficit, and not all of it. Of the two other terms V83 named, `extremesmallstep` (RISK V62)
is excluded by measurement - forced off, the same 1,000,000-event row moves by 0.1 pGy and 209
of 205,579,159 track-steps - and the discrete rates (RISK V78) are the largest candidate left,
together with the possibility that the residual is the photon rows' own -0.27%/-0.52% arriving
through a shower rather than anything on the lepton path. docs/RISK.md V95.

**And what the loss change was worth here: -14.2 pGy, -0.060%, which is NOT resolved on one
seed.** Two port runs of 1,000,000 events differ by 34 pGy of sampling noise, so 0.42 σ; the
change is real and deterministic but this row cannot measure it, and the place it IS resolved is
the gamma gate's five seeds (-0.0710 ± 0.0045 pGy, RISK V96; the five
shared their showers, V1122). The row ships at **-0.391%,
-2.75 σ**, and the direction is the same one the gate sees: the linear form takes slightly less
per short step than the inversion it replaces. What this row says about that is only that it is
small.

## The hadron rows, after P15 (2026-09-19)

P15 wires the inelastic interaction and the at-rest capture, so for the first time the sweep's
hadron rows compare two Geant4s rather than a Geant4 against a port with the whole of hadronic
inelastic scattering missing. `protonInelastic`, the two pion processes, the two kaon processes
and `G4NeutronGeneralProcess`'s inelastic sub-process all came OFF the Geant4 side's inactivation
list, and the three at-rest captures came off it too.

**The sweep found two defects before it found any physics, and both were in the comparison rather
than in the models.** They are worth reading before the table, because each of them produced a
row tens or hundreds of sigma out for a reason that is not a disagreement about physics.

### A process inactivated on one side only (docs/RISK.md V192)

The first full run read **alpha_840 at -39.27% (-201.8 sigma)**, alpha_1600 at **+81.50%** and
alpha_4000 at **+535.83%**, with every gamma and electron row bit-identical to its pre-P15 value.

`dInelastic`, `tInelastic`, `He3Inelastic`, `alphaInelastic` and `ionInelastic` are inactivated on
the Geant4 side because P9e's `G4BinaryLightIonReaction::Interact` is not wired - and the **port
kept its own copies ON**. So an ion drew an interaction length, reached the interaction, was
refused by name, and was disposed of by being killed with its kinetic energy deposited *at the
point of the refusal*, while the Geant4 column carried the same ion to the end of its range.
Measured on 20,000 alpha events at 840 MeV: **10,266 of 11,223 queued interactions refused
(91.5%), carrying 6.03e6 MeV - 36% of the beam's entire kinetic energy** - dumped in the water
upstream of the trapezoid the dose is scored in. At 1600 and 4000 MeV the refusals land *inside*
the trapezoid instead, which is why the same defect reads -39% on one beam and +536% on another.

A refusal whose sign depends on the geometry is not a tolerance. `G4GPU_ION_INELASTIC=0` holds the
same five processes off on the port side now, and both columns run the same physics list.

### A stage no run selected (docs/RISK.md V194)

The second is the mirror image. `TransportEngine`'s default is `HadronicStage::kStage1`, in which
a neutron carries `hadElastic` and `nCapture` as two separate processes **with no inelastic
sibling at all**, and a stopped negative hadron decays instead of being captured. A grep of the
repository for `SetHadronicStage` found the setter, two comments and no caller: every row of every
previous sweep was taken in it. So P15's two headline deliverables - the neutron's inelastic
sub-process and the at-rest capture - were wired to a configuration no production run reached,
while the Geant4 column had both. `G4GPU_HADRONIC_STAGE=final` selects `G4NeutronGeneralProcess`
as QBBC actually builds it, and the sweep sets it for every beam.

Neither switch can move a photon or an electron row: no gamma or electron shower in this
configuration makes an ion or a neutron, and both gates are inside `step_hadron` and
`step_neutral`. **`gamma_6` is carried through the re-run as the control that says so.**

### P9e's Interact, and a third defect the sweep found (2026-09-25)

P9e's `G4BinaryLightIonReaction::Interact` reached main at 3ea5035 and this branch at f8fef09, so
the five ion inelastic processes came OFF both sides of every column - the Geant4 list no longer
inactivates `dInelastic`/`tInelastic`/`He3Inelastic`/`alphaInelastic`/`ionInelastic`, and the
port no longer holds them off. The alpha rows compare the ion cascade now, not its absence.

**The first sweep after it found one more defect, and it was the port's.** proton_1000 read
**+29.2% (9.8 sigma)** with the port's rms at 2.3% of its dose against Geant4's 0.34% - a few
events depositing a great deal. The ledger said what: ions with kinetic energies near their own
rest mass. Every at-rest capture - a stopped pi- or mu- - was being snapped by `fill_result`
against the definition masses of whatever interaction last ran in its workspace slot, or against
a fresh slot's zeros, so a proton from a pi- capture left with 938 MeV it never had and a C12
with 11 GeV. `run_at_rest` never refilled `slot.pdg_mass`; `run_inelastic` always had. proton_210
is below the pion threshold and could not see it; the 09-19 sweep ran in stage 1, where nothing
is captured; and the test that called `run_at_rest` never called `fill_result` after it
(docs/RISK.md V199). The table below is after the fix.

**The gamma and electron rows are the 12:49 run and did not move.** Every port dose is
bit-identical to the 09-19 sweep's - 8.51719E-08 for the 6 MeV gamma gate, 3.31323E-07 and
2.37133E-07 for the 100 MeV and 1 GeV electrons - so nothing P15, P9e or the fixes did reached
them. The Geant4 column did move, within statistics, on gamma_100 and the electron beams, and
that is Geant4's own random stream and not physics: a 20 MeV electron run with and without the
five ion processes inactivated - which no electron shower in this configuration can reach -
reads 4.52294 against 4.52836 nGy. That is why e-_1000 reads -3.1 sigma against the new
reference where it read -1.7 against the old one; the row's 100,000-event Geant4 reference moves
by more than its own rms between seeds (README open question 5), and the port's dose is the
same to every digit.

#### The table, after P9e and the V199 fix

EM rows from the 12:49 run (their port doses are bit-identical before and after every fix
since); proton rows re-taken after V199; alpha rows at a TENTH of the counts above, because with
`Interact` wired every alpha interaction is a two-nucleus Binary cascade on one GPU thread and
the full counts would hold the shared card for ninety minutes (docs/RISK.md V193). "sigma" is the
difference over the quadrature sum of the two printed errors; "refused" is the SIZE group of the
port's ledger over its queued interactions, by name in `out/b1_sweep_p15d_*.refusals.txt`.

| beam | events | port (Gy) | G4 EM-only (Gy) | diff | sigma | refused, by name |
|---|--:|--:|--:|--:|--:|---|
| gamma 1 MeV | 2,000,000 | 1.27257E-08 | 1.27449E-08 | -0.15% | -0.5 | - |
| gamma 6 MeV | 2,000,000 | 8.51719E-08 | 8.56154E-08 | -0.52% | -1.8 | - |
| gamma 100 MeV | 1,000,000 | 5.46487E-07 | 5.47863E-07 | -0.25% | -0.9 | - |
| e- 20 MeV | 500,000 | 4.62726E-09 | 4.52836E-09 | +2.18% | +1.7 | - |
| e- 100 MeV | 300,000 | 3.31323E-07 | 3.32673E-07 | -0.41% | -1.6 | - |
| e- 1000 MeV | 100,000 | 2.37133E-07 | 2.40499E-07 | -1.40% | -3.1 | - (see above) |
| proton 210 MeV | 500,000 | 2.49555E-06 | 2.50078E-06 | -0.21% | -1.1 | 0 of 146,843 |
| proton 400 MeV | 300,000 | 6.59014E-07 | 6.58269E-07 | +0.11% | +0.4 | 0.37%: `Propagate1H1` 384 of 103,463 |
| **proton 1000 MeV** | 200,000 | 4.44892E-07 | 3.90403E-07 | **+13.96%** | **+17.2** | **8.5%: `Propagate1H1` 8,196 of 95,955, 7.75e6 MeV** |
| alpha 840 MeV | 30,000 | 4.80958E-07 | 4.91874E-07 | -2.22% | -2.7 | 1.07%: `kLightIonCascade` 306 of 28,866 |
| alpha 1600 MeV | 20,000 | 1.51532E-07 | 1.51496E-07 | +0.02% | +0.0 | 1.50%: `kLightIonCascade` 285, `Propagate1H1` 20 |
| **alpha 4000 MeV** | 10,000 | 7.70771E-08 | 6.69757E-08 | **+15.08%** | **+4.6** | **3.88%: `kLightIonCascade` 344 (1.14e6 MeV), `Propagate1H1` 218** |
| neutron 100 MeV | 500,000 | 133.107 nGy | 132.135 nGy | +0.74% | +0.9 | 0.009%: `Propagate1H1` 15 of 174,596 |

The neutron row is the `ref/b1neutron/` pair, `p15_neutron.mac` against `p15_neutron_port.mac`,
with the general process off on the Geant4 side so the ion processes can be named (V53) and the
port in the final stage.

**Eleven of thirteen rows are inside three sigma**, and the two that are not are the two with
the largest refused energy per interaction: proton_1000, where one interaction in twelve is a
nucleon on HYDROGEN and `Propagate1H1` is refused with ~950 MeV on it, and alpha_4000, where
`Interact`'s own `Propagate` refuses at 3.3 GeV each. Both carry the same signature V199 had - a
port rms larger than Geant4's (proton_1000 0.64% against 0.34%; alpha_4000 2.7% against 1.1%) -
which is what a few very large local deposits look like. The refusal's disposal deposits the
projectile's whole kinetic energy where the refusal happened (V192), and where that is inside the
trapezoid it is dose Geant4 would have carried onward with the leading nucleon.

**And the two rows outside three sigma are measured, not argued** (docs/RISK.md V201). A ledger
entry now books the energy a refused interaction's disposal deposits INSIDE the scorer: 208,945
MeV of proton_1000's scored energy in 50,000 events (17.5%) and 157,092 MeV of alpha_4000's in
10,000 (18.9%). Without it the port would read 91.29 and 62.53 nGy against Geant4's 97.60 and
66.98 - so Geant4 sits inside the bracket those refusals define in both, and the disposal of
P9's two refused arms (a nucleon on hydrogen; `Propagate` refusing inside `Interact`) is
sufficient to explain both excesses.

## The hydrogen target, after P18 (2026-09-26)

P18 ported `G4BinaryCascade::Propagate1H1`, the first of those two arms (docs/PORTED.md 2.1.10),
and re-ran the three rows it touches with the same script and counts: proton_1000 at 200,000,
alpha_4000 at 10,000 - a tenth of its count, as above - and the neutron pair at 500,000. "aaf0552" is the port
BEFORE the change built with the same CUDA 12.9 toolkit as the P18 column - compiled from a clean
copy of that commit, not the 12:49 table's number above, which CUDA 11.6 built. The Geant4
columns are fresh runs and read the same as the table above to every digit.

| beam | events | port, aaf0552 | port, P18 | Geant4 | diff before | diff after | refused, by name: before / after |
|---|--:|--:|--:|--:|--:|--:|---|
| **proton 1000 MeV** | 200,000 | 4.45528E-07 | **3.87985E-07** | 3.90403E-07 | +14.12%, +17.4 σ | **-0.62%, -1.3 σ** | 8.52%: `Propagate1H1` 8,181 of 95,974 / 0.004%: `kBinaryRefused` 4 of 99,743 |
| neutron 100 MeV | 500,000 | 133.056 nGy | 133.068 nGy | 132.135 nGy | +0.70%, +0.9 σ | +0.71%, +0.9 σ | 0.009%: `Propagate1H1` 15 of 174,615 / none |
| alpha 4000 MeV | 10,000 | 7.77456E-08 | 7.51027E-08 | 6.69757E-08 | +16.08%, +4.8 σ | +12.13%, +3.7 σ | 3.96%: `kLightIonCascade` 344, `Propagate1H1` 227 / 2.37%: `kLightIonCascade` 344 |

**proton_1000 is inside two sigma now, and V201's bracket is what said it would be.** Its port rms
went from 0.64% of the dose to 0.34%, which is Geant4's: the signature of a few interactions
each dumping a GeV where it was refused is gone with them. The price is on the loop clock - 197 s
to 274 s - because the hydrogen interactions run now, and every one of them below about 490 MeV
spends 200 elastic scatters on one thread before returning the last (docs/RISK.md V204: that is
Geant4's answer and it is transcribed). The neutron row does not move - its hydrogen interactions
are all below that turn-on and come back as elastic scatters - and has no inelastic refusal left.
alpha_4000 loses a quarter of its excess and stays outside three sigma on the other arm,
`kLightIonCascade`, which still puts 16.3% of the scored energy in the trapezoid. docs/RISK.md
V206 has the ledgers.

## The photon and electron rows, after P19 (2026-09-27)

P19 wired `photonNuclear`, `electronNuclear`, `positronNuclear` and `muonNuclear` (docs/PORTED.md
2.1.16), so all four came OFF the Geant4 side's inactivation list - and with them the photon's
`/process/em/UseGeneralProcess false`, which existed only so that `photonNuclear`, a sub-process
of `G4GammaGeneralProcess`, could be inactivated at all. Both Geant4 photon columns now run the
general process as QBBC ships it, and so does the port (`had::GammaGeneralProcess::kOn`, the
default); `muonNuclear` was never on the list. The six photon and electron beams were re-run one
at a time at the sweep's counts, `-SkipQBBC`, each side twice:

- **before**: main at e99c870 built with CUDA 12.9 - the same toolkit as the P19 column, not the
  12:49 table's 11.6 build - against the Geant4 column with the four processes inactivated. That
  column reproduced the 12:49 table to every printed digit (Geant4 is seeded).
- **after**: this branch against the new column.

| beam | events | port, before | G4 EM-only, before | diff, sigma | port, after | G4 EM-only, after | diff, sigma |
|---|--:|--:|--:|--:|--:|--:|--:|
| gamma 1 MeV | 2,000,000 | 1.27258E-08 | 1.27449E-08 | -0.15%, -0.5 | 1.27258E-08 | 1.27519E-08 | -0.20%, -0.7 |
| gamma 6 MeV | 2,000,000 | 8.51880E-08 | 8.56154E-08 | -0.50%, -1.7 | 8.51879E-08 | 8.56463E-08 | -0.54%, -1.9 |
| **gamma 100 MeV** | 1,000,000 | 5.45028E-07 | 5.47863E-07 | -0.52%, -1.9 | 5.46105E-07 | 5.48806E-07 | **-0.49%, -1.8** |
| e- 20 MeV | 500,000 | 4.65685E-09 | 4.52836E-09 | +2.84%, +2.3 | 4.73191E-09 | 4.63444E-09 | +2.10%, +1.7 |
| e- 100 MeV | 300,000 | 3.32408E-07 | 3.32673E-07 | -0.08%, -0.3 | 3.31024E-07 | 3.33225E-07 | -0.66%, -2.6 |
| **e- 1000 MeV** | 100,000 | 2.36786E-07 | 2.40499E-07 | -1.54%, **-3.5** | 2.36520E-07 | 2.38421E-07 | **-0.80%, -1.8** |

Errors are B1's printed rms: 2.6E-11, 1.7E-10, 1.1E-09, 4.1E-11, 6.0E-10 and 7.5E-10 Gy on both
sides of every row. **Refused, by name: nothing, in any beam** - no ledger block was printed. Each
run's own count of what reached a nucleus:

| beam | photonNuclear | e-/e+/mu-nuclear | zone-3 photon hand-offs to conversion (V207) | P15 interactions (from their hadrons) |
|---|--:|--:|--:|--:|
| gamma 1 MeV | 0 | 0 | 0 | 0 |
| gamma 6 MeV | 1 | 0 | 0 | 0 |
| gamma 100 MeV | 835 | 31 | 649 | 5 |
| e- 20 MeV | 13 | 0 | 0 | 0 |
| e- 100 MeV | 1,177 | 46 | 0 | 7 |
| e- 1000 MeV | 852 | 84 | 293 | 11 |

**The two rows the P19 brief named land inside the band.** gamma_100 moves from -1.9 to -1.8
sigma. e-_1000 was the one row outside three sigma, at -3.5 against a 100,000-event reference
whose own run-to-run spread P14d measured at 0.69% (the section above); it reads -1.8 now. What
moved is mostly the reference: the port by -0.11% (0.25 sigma of a before/after difference) and
Geant4 by -0.86% (1.9 sigma) - a new process list on a seeded Geant4 is a new random stream, the
same effect that moved this row's reference between the 09-19 and 12:49 runs. At this row's
statistics neither side's nuclear processes are resolved, and the claim is only that the row is
inside the band on the like-for-like list, as P14d's 1,000,000-event run already suggested it
would be.

**e-_100 moved the other way, from -0.3 to -2.6 sigma**: the port by -0.42% (1.6 sigma of its own
before/after difference) and Geant4 by +0.17% (0.6 sigma). Inside the band, and not resolved as
physics: a 1,000,000-event pair is what would say whether any of it is the 1,223 nuclear
reactions the row now has.

**gamma_1 is the bit-identity the brief asked for, measured in the sweep itself**: the port reads
1.27258E-08 before and after, every digit, because no photon of a 1 MeV beam reaches 2 m_e. Its
Geant4 column moved by 0.055% (0.2 sigma), which is the general process's own tables replacing
the separate processes' - the port's does not see that switch at all.

**What the rows cost the port's clock** is docs/RISK.md V211, and it is not small above 10 MeV:
gamma_100's loop is 10.4 s against main's 1.9, because five of its photo-nuclear hadrons queue a
P15 interaction and the stack raise that follows pages the card (V190's cost, which a hadron beam
has always paid). e-_100 goes the other way, 15.6 s on main to 11.3 s here: main raised the stack
at its first Coulomb recoil ion, which queues nothing, and P19 moved the raise to the first queued
interaction (V210).

## The destroyed nucleus, after P20 (2026-09-27; beams measured 2026-10-02)

P20 transcribed `G4BinaryCascade::FillVoidNucleusProducts`, the branch `Propagate` leaves by when
the collision loop has knocked every proton out of the target (docs/PORTED.md 2.1.10), and found
two of P9e's own on the way: `DeExciteSpectatorNucleus` handed the wrong four-vector (docs/RISK.md
V214), and the swapped frame of an ion on hydrogen one ulp off on every event (V216). Before any
of it the ledger named what was left of `kLightIonCascade` on the two alpha beams (V212): **every
one of its refusals was that branch** - 309 of alpha_840's 28,958 queued interactions and 344 of
alpha_4000's 14,489.

The two alpha rows at a tenth of the counts, as since P9e, `-SkipQBBC`, both ports built with the
same CUDA 12.9 toolkit and linking the same sixteen stepping objects (main's d7f6015): "before" is
the instrument commit 20795e5 from a clean `git archive` with the three units it changes
compiled, "after" this branch at e35ce20. The Geant4 column is seeded and reads the same to
every digit.

| beam | events | port, before | port, P20 | Geant4 | diff before | diff after | refused, by name: before / after |
|---|--:|--:|--:|--:|--:|--:|---|
| alpha 840 MeV | 30,000 | 4.83462E-07 ± 2.90E-09 | 4.83622E-07 ± 2.89E-09 | 4.91874E-07 ± 2.90E-09 | -1.71%, -2.1 σ | -1.68%, -2.0 σ | 1.07%: `kLightIonCascade` 309 of 28,958, all `FillVoidNucleusProducts` / **none** of 29,117 |
| **alpha 4000 MeV** | 10,000 | 7.50791E-08 ± 2.05E-09 | **6.44201E-08 ± 6.83E-10** | 6.69757E-08 ± 7.11E-10 | +12.10%, +3.7 σ | **-3.82%, -2.6 σ** | 2.37%: `kLightIonCascade` 344 of 14,489 (1.15e6 MeV, 132,613 of it in the scorer), all `FillVoidNucleusProducts` / 0.054%: 7 secondaries of a species `core/particle.cuh` has no row for (648 MeV) and 1 GenericIon outside AME2012, of 14,861 |

Both builds also book, on both beams, what is not the cascade's: the same eight rows on
alpha_4000, and 2 steps of an ion's delta-ray channel on alpha_840 (V200's per-step count).

**At a tenth of the counts the 4 GeV alpha lands inside the band, and its rms is Geant4's.** The
excess V206 left (+12.1%) is gone with the refusals that made it, and the port's rms falls from
2.73% of its dose to 1.06% against Geant4's 1.06%: the few interactions that each dumped a GeV
where they were refused are answered. Neither alpha beam has an interaction without a final state
any more. alpha_840 hardly moves (+0.03%), because its 309 destroyed nuclei put 9,694 MeV of
their 145,864 inside the trapezoid.

**At the full counts neither row is inside it, and the difference is the ion-inelastic chain.**
The same build at the sweep's own counts, and with the five ion inelastic processes held off on
BOTH sides (`G4GPU_ION_INELASTIC=0`; `alphaInelastic`, `dInelastic`, `tInelastic`,
`He3Inelastic`, `ionInelastic` inactivated in Geant4) - docs/RISK.md V217:

| beam | events | port, P20 | Geant4 | diff |
|---|--:|--:|--:|--:|
| alpha 840 MeV | 300,000 | 4.87999E-06 ± 9.15E-09 | 4.93621E-06 ± 9.17E-09 | **-1.14%, -4.3 σ** |
| alpha 4000 MeV | 100,000 | 6.46782E-07 ± 2.16E-09 | 6.64032E-07 ± 2.21E-09 | **-2.60%, -5.6 σ** |
| alpha 840 MeV, the five ion processes OFF on both sides | 300,000 | 7.38301E-06 ± 1.01E-08 | 7.38942E-06 ± 1.01E-08 | -0.09%, -0.5 σ |
| alpha 4000 MeV, the five ion processes OFF on both sides | 100,000 | 5.12479E-07 ± 1.21E-09 | 5.13060E-07 ± 1.21E-09 | -0.11%, -0.3 σ |

The full-count ledgers: alpha_840 290,298 interactions queued, none refused (5 GenericIons
outside AME2012, 87.7 MeV; 11 delta-ray steps); alpha_4000 148,687 queued, 77 unsupported-species
secondaries (8,913 MeV) and 9 GenericIons (322 MeV) - 0.058% - and 25 delta-ray steps.

With the ion processes off the two agree to 0.1% at both energies, and the energy every class
of product carries out of an alpha reaction agrees with Geant4's to under 1% (V217) - so what
parts the rows is downstream of the reaction. **It is the neutron, and the difference is in
Geant4** (docs/RISK.md V219). Three more beams at the same settings - a deuteron and an He3 at the
alpha's 1 GeV per nucleon, and a 1 GeV neutron - and two more Geant4 configurations: the neutron's
general process switched off (ref/b1neutron), and switched on with one ordering inside
`G4NeutronGeneralProcess::PostStepGetPhysicalInteractionLength` reversed (ref/b1ngp, new):

| beam | events | port | Geant4 as QBBC ships it | general process off | reordered |
|---|--:|--:|--:|--:|--:|
| neutron 100 MeV | 500,000 | 133.066 nGy | 224.945: **-40.8%, -74.1 σ** | 132.135: +0.7% | 133.458: -0.3%, -0.4 σ |
| neutron 1000 MeV | 100,000 | 78.435 nGy | 123.873: **-36.7%, -33.3 σ** | 78.053: +0.5%, +0.3 σ | 76.996: +1.9%, +1.2 σ |
| deuteron 2000 MeV | 100,000 | 269.699 nGy | 279.007: -3.34%, -4.8 σ | 272.586: -1.1%, -1.5 σ | 272.207: -0.9%, -1.3 σ |
| alpha 4000 MeV | 100,000 | 646.782 nGy | 664.032: -2.60%, -5.6 σ | 650.008: -0.5%, -1.1 σ | **647.871: -0.2%, -0.4 σ** |
| He3 3000 MeV | 100,000 | 592.169 nGy | 600.455: -1.38%, -3.0 σ | 592.855: -0.1%, -0.2 σ | - |
| alpha 840 MeV | 300,000 | 4.87999 µGy | 4.93621: -1.14%, -4.3 σ | 4.90857: -0.6%, -2.2 σ | - |

With their ion processes off, the deuteron and He3 rows read -0.54% (-1.6 σ) and -0.01%; with
the neutron's inelastic off on both sides (Geant4's general process off and `neutronInelastic`
inactivated, the port in `kStage1`) the 1 GeV neutron reads 4.023 against 4.102 nGy (-0.4 σ).

`G4NeutronGeneralProcess` refreshes its cross section for the material the track is NOW in
before it charges the step just taken, so a step that ended on a boundary is charged at the next
material's mean free path; `G4HadronicProcess` and `G4GammaGeneralProcess` charge it at the one
it was taken with. A neutron's every surviving step ends on a boundary, and water charged at
bone's mean free path sends neutrons into the trapezoid with their interaction lengths used up.
The port draws every length afresh each step, which is the reordered column exactly. ref/b1ngp
with the stock class reads exampleB1's own 123.873 and 664.032 to every digit; reordered, it
lands on the port.

**So the alpha rows' full-count residual is not the ion cascade's, and the neutron row has never
been compared against QBBC as it ships**: ref/b1neutron, the P15 and P18 reference, is Geant4
with the general process off. Reproducing 11.1.1's order means carrying the interaction length on
the neutron's track (`step_neutral`, a `TrackState` field); P20 does not, and names it.

## The neutron's interaction length carried, after P22 (2026-10-04)

P22 transcribes the line P20 found (docs/RISK.md V219): `G4NeutronGeneralProcess` keeps
`theNumberOfInteractionLengthLeft` across a neutron's steps and charges the step just taken at the
mean free path of the material the neutron is in NOW, so a step that ended on a boundary is
charged at the NEXT material's. The count rides on the neutron's track since P22 and that order is
the port's default; the order every neutron row above was measured in - each step charged at the
length it was taken with, which drawing every length afresh reproduces - stays selectable as
`G4GPU_NEUTRON_GP_ORDER=reordered` (docs/RISK.md V231).

**THE NEUTRON ROWS ARE COMPARED WITH QBBC AS IT SHIPS FOR THE FIRST TIME.** Until P20 every neutron
reference here was Geant4 with the general process OFF (`ref/b1neutron`, the 132.135 nGy of the
P15 and P18 tables), against which the reordered port agreed; QBBC as it ships was 74 and 33
sigma away. The six beams V219 measured, at its counts and settings - which `ref\b1ngp\rows.ps1`
now writes down, for both sides: the port at main's b40c836 ("before", docs/RISK.md V230) and at
this branch ("after"), Geant4 re-run on `ref/b1ngp` with `B1NGP_PATCH=0` (QBBC as it ships, reading
exampleB1's own numbers to every digit) and `=1` (the reordered process). Doses in nGy (µGy for
alpha_840), B1's printed rms:

| beam | events | port before | port after | Geant4 as QBBC ships | before | after | Geant4 reordered |
|---|--:|--:|--:|--:|--:|--:|--:|
| neutron 100 MeV | 500,000 | 133.066 ± 0.754 | **226.392 ± 0.989** | 224.945 ± 0.985 | -40.85%, -74.1 σ | **+0.64%, +1.0 σ** | 133.458 ± 0.757 |
| neutron 1000 MeV | 100,000 | 78.435 ± 0.837 | **122.759 ± 1.069** | 123.873 ± 1.079 | -36.68%, -33.3 σ | **-0.90%, -0.7 σ** | 76.996 ± 0.830 |
| deuteron 2000 MeV | 100,000 | 269.699 ± 1.364 | 278.780 ± 1.402 | 279.007 ± 1.403 | -3.34%, -4.8 σ | -0.08%, -0.1 σ | 272.207 ± 1.383 |
| alpha 4000 MeV | 100,000 | 646.783 ± 2.160 | 661.007 ± 2.193 | 664.032 ± 2.206 | -2.60%, -5.6 σ | -0.46%, -1.0 σ | 647.871 ± 2.177 |
| He3 3000 MeV | 100,000 | 592.169 ± 1.954 | 601.955 ± 1.969 | 600.455 ± 1.952 | -1.38%, -3.0 σ | +0.25%, +0.5 σ | 586.284 ± 1.932 |
| alpha 840 MeV | 300,000 | 4.87999 ± 0.00915 | 4.89442 ± 0.00913 | 4.93621 ± 0.00917 | -1.14%, -4.3 σ | **-0.85%, -3.2 σ** | 4.92770 ± 0.00918 |

The neutron row is neutron_100 on P15's macro (`ionElastic` inactivated alone) and every other row
on this sweep's `$emOnly` list for a hadron beam; the port side is the final stage and 32 live
tracks an event, as for every hadron beam above.

**Five of six are inside 1.04 sigma**, and the order moves each row in the port by what it moves
it in Geant4 - shipped over reordered +68.6% and +60.9% on the two neutron beams, against the
port's after over before +70.1% and +56.5%; +2.5% against +2.2% on alpha_4000. The ion rows V219
traced to the neutron close with it: alpha_4000 from -5.6 sigma to -1.0, deuteron from -4.8 to
-0.1, He3 from -3.0 to +0.5.

**alpha_840 is the one outside, at -3.2 sigma, and not for this reason**: the order is worth
+0.17% of it in Geant4 and +0.30% in the port, and with the five ion inelastic processes held off
on both sides it agrees to -0.09% (docs/RISK.md V217) - so what is left is in the ion-inelastic
chain at 210 MeV per nucleon. Named in docs/RISK.md V232 and left to the package that owns that
chain.

**The reordered switch reproduces the before column to every digit** - 133.066 ± 0.754 and
78.435 ± 0.837 nGy, with the same interactions queued and the same ledgers - so a comparison
against `ref/b1neutron` (`ref/b1hadron/p15_neutron.mac`'s partner sets the variable) or any number
in the tables above can be repeated exactly. Every run in which the general process acts prints
the order it ran in (`neutron general process: 11.1.1 order, ...`).

**What Geant4 counts**, the instrument's three numbers per run (lengths carried into a step,
across a change of material, used up by the charge so the neutron interacts where the step
begins): 75,288 lengths of the 100 MeV beam's 1,391,824 used up under the shipped process, 13,690
of the 1 GeV beam's 354,363, and 4,847 to 17,058 on the ion beams - and none under the reordered
one in any row. Every carried length in B1 crosses a change of material.

**The port's clock**, loop time before and after (one run each, not paired): neutron_100 333 s
to 350 s, neutron_1000 136 to 149, deuteron 258 to 263, alpha_4000 506 to 479, He3 458 to 393,
alpha_840 1128 to 864. The neutron beams pay for more interactions (195,603 queued against
174,618 at 100 MeV); the ion beams ran FASTER, which the order cannot do, so those three are the
machine's four hours apart and not a measurement. The 100 MeV batch ran 786 iterations against
451 because two neutrons crawled along a
bone face in 1e-7 mm pushes - the navigator's tangent case, which 11.1.1's order reaches by making
neutrons interact on faces; nothing was abandoned and no other row's iteration count moved
(docs/RISK.md V232).

## The strange species on tracks, after P23a (2026-11-06)

P23a gives the sixteen strange species QBBC transports - K0S, K0L, lambda, sigma+-, sigma0, xi0, xi-,
omega- and the seven anti-hyperons - tracks of their own (docs/RISK.md V240-V243). Two beams that
make them in quantity, 10 GeV proton and pi+, and the existing row most likely to move, proton_1000.
The port is this branch at G4GPU_HADRONIC_STAGE=final with the DEFAULT 4 live tracks an event (the
sweep's 32 did not fit beside 2.4 GB of desktop on the card: CUDA out of memory, V244); "refused" is
the same binary with `G4GPU_STRANGE_TRACKS=0`, which refuses the sixteen at emission as before P23a.
Geant4 is 11.1.1 serial (ref/run/runb1.bat), QBBC as it ships and with this sweep's EM-only list
inactivated (hBrems, hPairProd, ionElastic). Doses as B1 prints them, with its rms.

| beam | events | port | port, strange refused | G4 QBBC | G4 EM-only | port vs QBBC |
|---|--:|--:|--:|--:|--:|--:|
| proton 10 GeV | 500,000 | 2.58393 uGy +/- 9.44 nGy | 2.56649 +/- 9.40 | 2.14589 +/- 6.21 | 2.15074 +/- 6.22 | +20.4%, +38.8 sigma |
| pi+ 10 GeV | 500,000 | 1.77059 uGy +/- 5.41 nGy | 1.74461 +/- 5.34 | 1.67928 +/- 4.55 | 1.68302 +/- 4.54 | +5.4%, +12.9 sigma |
| proton 1000 MeV | 200,000 | 391.888 nGy +/- 1.338 | - | 391.654 +/- 1.337 | 390.403 +/- 1.329 | +0.06%, +0.1 sigma |

**The strange share** - port minus port-refused: +0.68% of the 10 GeV proton's dose (+1.3 sigma) and
+1.49% of the pi+'s (+3.4 sigma). Refused, the two beams booked 12,305 strange secondaries
(1.90e7 MeV) and 23,690 (3.96e7 MeV), K0S/K0L and lambda the most; with the tracks, none.

**The 10 GeV rows are not inside the band, and not because of the strange species.** Refused, as
before P23a, they already read +19.6% and +3.9% against QBBC; the strange tracks add dose on top. The
excess is above 1 GeV (proton_1000 agrees), predates this package, and is opened in docs/RISK.md
V244. The port still loses the eta and the eta' on both beams (no ParticleType; 2.30e7 and 4.95e7 MeV
of kinetic energy), which would LOWER its dose - so whatever puts the excess in is larger still.

**proton_1000 is unchanged within its band**: +0.38%, +0.8 sigma against the sweep's own EM-only
number, which Geant4 reproduces here to the digit. The B1 gamma gate (exampleB1 -n 2000000) reads
1.19 sigma and b1_gpu_sched 1.0007; the proton depth-dose comparison is OK.
## P26: the photon on G4GammaGeneralProcess's own tables, and the ion's CorrectionsAlongStep

**The 6 MeV gamma gate**, 2,000,000 events at the default seed and `/random/setSeeds 1..4`, one
build, `G4GPU_GAMMA_GENERAL_TABLES=0` (P1's models and P21's table 9 - the pre-P26 photon,
V223's column to every printed digit) against the default (the general process's own tables,
docs/RISK.md V246):

| seed | models, pGy | tables, pGy | tables - models |
|--:|--:|--:|--:|
| default | 425.921 | 426.028 | +0.107 |
| 1 | 426.125 | 426.201 | +0.076 |
| 2 | 426.944 | 427.261 | +0.317 |
| 3 | 427.535 | 427.657 | +0.122 |
| 4 | 427.510 | 427.590 | +0.080 |

+0.140 +/- 0.045 pGy (+0.033%), towards Geant4's 427.385 +/- 0.870: 1.1915 sigma at the default
seed before, 1.1045 after. V225's scratch read of the totals alone measured +0.153 +/- 0.013.
Those seeds shared their showers (V1122), so neither +/- is that of five independent pairs.

**The ion's correction** (`G4VEmModel::CorrectionsAlongStep` under `isIon`, V247) acts on He3 and
real nuclei only, never on the alpha or deuteron primaries - so the alpha_840, alpha_4000 and
deuteron rows can move through it only by their He3 and GenericIon fragments' last steps.

**THE HADRON SWEEP ROWS WERE NOT TAKEN.** Two attempts, both on this branch's engine: at the default
`G4GPU_HADRONIC_STAGE` (stage 1, not the sweep's configuration) He3 3000 MeV read 561.163 nGy and the
deuteron 244.618, not comparable with V232's final-stage column; with `G4GPU_HADRONIC_STAGE=final` all
four beams (He3, deuteron, alpha 4000, alpha 840) stopped at `transport_run_impl.cuh:1476` with CUDA out
of memory on the 3070, which had 3.9 GB in use by other processes at the time (the automatic batch
sized 1,714,256 events against 5.90 GB free). The lead's gate then held the GPU for the rest of the
session. Owed: the four rows against V232's QBBC column (600.455, 279.007, 664.032, 4.93621 uGy),
at the sweep's configuration, on a free card.

## P23c: the anti-nucleon family (2026-11-16)

P23c gives the antiproton its hadronic processes - G4ComponentAntiNuclNuclearXS for hadElastic and
the inelastic process, G4AntiNuclElastic above 100 MeV, FTFP at every energy - and puts the
anti-neutron and the four light anti-nuclei on tracks (docs/RISK.md V250-V255). One beam that
exercises all of it, and the rows that must not move. The port at G4GPU_HADRONIC_STAGE=final with the
default live-track count, on the 3070; Geant4 11.1.1 serial through ref/run/runb1.bat.

| beam | events | port before (c0c022b) | port after | G4 QBBC | G4, pbar hadronics off | after vs QBBC |
|---|--:|--:|--:|--:|--:|--:|
| anti_proton 1000 MeV | 200,000 | 239.336 nGy +/- 0.400 | 751.091 +/- 3.949 | 623.26 +/- 2.586 | 239.603 +/- 0.400 | **+20.5%, +27.0 sigma** |
| proton 1000 MeV | 200,000 | 391.883 nGy +/- 1.338 | 391.883 +/- 1.338 | 391.654 +/- 1.337 (V244) | - | +0.06%, unchanged |

**Before**, the port was Geant4 with the antiproton's three hadronic processes inactivated, to 0.47
sigma, and its refusal ledger was empty - every gap of the family was a structural zero (no cross
section, so no interaction and no stopped antiproton). **After**, the family books nothing, and the
beam lands 20.5% above QBBC: the hadronic share is +33% (512 against 384 nGy). The cross sections and
the elastic final state are Geant4's exactly, so the excess is FTFP's annihilation and what it
makes - the same sign as the 10 GeV proton and pi+ rows of P23a's section (README open question 9),
on a beam with one model and an EM part that is Geant4's. Not diagnosed here (V255).

**The gates, to the digit.** exampleB1 -n 2000000: 426.028 pGy, 1.10452 sigma (unchanged);
b1_gpu_sched 2000000: 427.699 pGy, ratio 1.0007 (unchanged).
## P26b: an ion's delta rays, sampled (2026-11-16)

P26b retires `kIonDeltaRay` for every real ion G4ENSDFSTATE has a ground-state row for: the rate is
GenericIon's at the scaled energy times the dynamic q2, the spectrum is the ion's own definition's,
with the spin and magnetic moment `G4IonTable::CreateIon` reads (docs/RISK.md V259-V261). The five
ion-beam rows of V232, on this branch, at the DEFAULT live-track count (`G4GPU_LIVE_PER_EVENT`
unset: the 32 this sweep used does not fit beside the desktop on the 3070, V244, and the lead's
rule of 2026-11-16 forbids it), `G4GPU_HADRONIC_STAGE=final`, the 3070 alone:

| beam | events | port, P26b | Geant4 QBBC | diff | port, V232 | ion delta-ray steps refused, before / after |
|---|--:|--:|--:|--:|--:|--:|
| deuteron 2000 MeV | 100,000 | 278.805 ± 1.401 nGy | 279.007 ± 1.403 | -0.07%, -0.1 σ | 278.780 | 3 / 0 |
| He3 3000 MeV | 100,000 | 601.968 ± 1.970 nGy | 600.455 ± 1.952 | +0.25%, +0.5 σ | 601.955 | 9 / 0 |
| alpha 4000 MeV | 100,000 | 661.034 ± 2.193 nGy | 664.032 ± 2.206 | -0.45%, -1.0 σ | 661.007 | 25 / 0 |
| alpha 840 MeV | 300,000 | 4.89449 ± 0.00913 µGy | 4.93621 ± 0.00917 | -0.85%, -3.2 σ | 4.89442 | 11 / 0 |
| neutron 100 MeV | 500,000 | 226.393 ± 0.989 nGy | 224.945 ± 0.985 | +0.64%, +1.0 σ | 226.392 | 9 / 0 |

**The ions that open the window on these beams are fragments in the AIR around the phantom, at
0.45-1.25 MeV per nucleon** - Li6, Li7, Be7, Be9, B10, C12, C13, N13, N14 (V259) - where air's
990 eV cut opens it; none heavier than He3 reached water's 147 MeV/u. At those energies the model
is G4BraggIonModel, which has no form factor, so the spin the package reads is not exercised by any
B1 beam; the channel is. Every row sits within 0.07 nGy of V232's, which ran before P26 at 32 live
tracks an event, so what P26, this package and the pool size changed together moves no row by more than
two hundredths of its rms; alpha_840's -3.2 σ is V232's, in the ion-inelastic chain.

The 1 GeV neutron row (ledger 0 before) and the B1 gamma gate were not re-run: no real ion opens the
window on the first, and the second has none.
## P28: the FTFP excess - the residual nucleus (2026-11-17)

The three beams whose interactions are FTFP's sat 4-20% above QBBC (V244, V255; README open
questions 9 and 10). The cause is one missing call: FTFP's hand-over never de-excited the residual
nucleus, so `FillResult` turned its excitation - a mean 164 MeV per 1 GeV antiproton interaction
in this phantom, 271 MeV per 10 GeV proton one - into the kinetic energy of an ion that stops in
microns (docs/RISK.md V264). De-excited as `G4GeneratorPrecompoundInterface` de-excites it (V265),
on this branch, `G4GPU_HADRONIC_STAGE=final`, the default live-track count, the Titan V; Geant4
11.1.1 serial (ref/run/runb1.bat), as it ships and with `Decay` inactivated for eta and eta' - the
port refuses both at emission (no ParticleType, V240), so that is the like-for-like column:

| beam | events | port before | port after | G4 QBBC | G4, eta/eta' dropped | after vs dropped | after vs QBBC |
|---|--:|--:|--:|--:|--:|--:|--:|
| anti_proton 1000 MeV | 200,000 | 751.091 nGy +/- 3.949 | 595.215 +/- 2.488 | 623.26 +/- 2.586 | 590.583 +/- 2.470 | +0.78%, +1.3 sigma | -4.5%, -7.8 sigma |
| proton 10 GeV | 500,000 | 2.58393 uGy +/- 9.44 nGy | 2.11791 +/- 6.14 nGy | 2.14589 +/- 6.21 | 2.12290 +/- 6.21 | -0.24%, -0.6 sigma | -1.3%, -3.2 sigma |
| pi+ 10 GeV | 500,000 | 1.77059 uGy +/- 5.41 nGy | 1.62469 +/- 4.41 nGy | 1.67928 +/- 4.55 | 1.63668 +/- 4.42 | -0.73%, -1.9 sigma | -3.3%, -8.6 sigma |
| proton 1000 MeV | 200,000 | 391.883 nGy +/- 1.338 | 391.883 +/- 1.338 | 391.654 +/- 1.337 | - | - | +0.06%, unchanged |

**Like for like, all three are inside their band.** Against QBBC as it ships they are now BELOW it
by what the eta and eta' carry in Geant4 - 5.2%, 1.1% and 2.5% of the dose, the two Geant4
columns' own difference. That is the gap the port's ledger has booked on every one of these runs
(eta/eta' and their kinetic energy: 18,926 and 5.06e6 MeV, 17,621 and 2.28e7 MeV, 21,254 and
4.95e7 MeV) and that V244 and V255 read as making the excess larger: it was, and the excess was
hiding it. It closes with an eta and eta' ParticleType and their decays, not here.

**The tape.** `G4GPU_FTFP_TAPE=N` prints one row per FTFP final state the interaction kernel
applies (`tools/ftfp_tape.pl` summarises): for 20,000 antiprotons, 10,868 interactions, 89.6% in
flight between 900 and 1000 MeV and 1.6% at rest; residual E* 164 MeV in flight and 36 at rest,
now spent on evaporation, and the A > 4 kinetic energy the transport receives 1.4 MeV.

**The gates, to the digit.** exampleB1 -n 2000000: 426.028 pGy, 1.10452 sigma; b1_gpu_sched
2000000: 427.699 pGy, ratio 1.0007.

## P25: ionElastic wired for every real nuclide (2026-11-17)

P25 gives the real nuclides (GenericIon) `G4IonElasticPhysics`' own process - `ionElastic`,
G4ComponentGGNuclNuclXsc with G4NuclNuclDiffuseElastic - which the port had refused as a structural
zero since P8c (docs/RISK.md V267-V271). d, t, He3 and alpha keep hadElastic: the constructed QBBC
gives ionElastic to GenericIon's manager alone. The four ion rows, the port before and after on one
engine that differs only in the GenericIon stepping kernel, `G4GPU_HADRONIC_STAGE=final`, the
default live-track count, the Titan V alone. The Geant4 column is exampleB1 (serial) on the same
macros through ref/b1ion, which reads the same dose and counts ionElastic:

| beam | events | port before | port after | Geant4 QBBC | after vs QBBC | ionElastic in Geant4 (expected) |
|---|--:|--:|--:|--:|--:|--:|
| deuteron 2000 MeV | 100,000 | 278.805 ± 1.401 nGy | 278.805 ± 1.401 | 280.883 ± 1.421 | -0.74%, -1.0 σ | 2 (5.4) |
| He3 3000 MeV | 100,000 | 601.968 ± 1.970 nGy | 601.968 ± 1.970 | 602.208 ± 1.973 | -0.04%, -0.1 σ | 8 (7.9) |
| alpha 4000 MeV | 100,000 | 661.034 ± 2.193 nGy | 661.034 ± 2.193 | 663.423 ± 2.204 | -0.36%, -0.8 σ | 10 (10.2) |
| alpha 840 MeV | 300,000 | 4.89449 ± 0.00913 µGy | 4.89448 ± 0.00913 | 4.93231 ± 0.00917 | -0.77%, -2.9 σ | 28 (26.3) |
| C12 12000 MeV | 50,000 | refused | 1.5713 µGy ± 6.33 nGy (P30 with V277's fix; the P30 section) | 1.59042 µGy ± 6.39 nGy | -1.20%, -2.1 σ | 32,224 (31,943) |

**ionElastic moved no row by a digit but alpha_840's last**, and that is the measurement, not a
failure to reach the process: Geant4 itself makes 2-28 such interactions on these beams, every one
with a recoil under the 70 keV cut (eV to sub-keV, deposited as NIEL, under 1e-3 MeV a beam), on
fragments whose ranges are micrometres to millimetres against a 6-30 cm mean free path. Its value is
completeness of QBBC: the per-volume cross section, the real PostStepDoIt and the recoils above the
cut are Geant4's to the last bit (tests/test_ion_elastic.cu). The ion ledger has no elastic row
before or after - it never had one, the gap was in the cross section.

**The C12 beam was Geant4's alone** when P25 measured it. It is the one beam whose PRIMARY carries
ionElastic - 0.64 interactions per primary across the phantom, 50 times the four rows above
together - and the port could not fire a GenericIon primary (no `/gun/ion`; the seeding kernel wrote
no nuclide). **P30 gave the gun its nuclide** and the port fires it now, 26% low: the transport of
the seeded C12 is Geant4's (-0.6 σ with ion-inelastic off on both sides), and the deficit is the
interaction kernel handing every nucleus charge 1 (docs/RISK.md V276; the P30 section below).
ref/b1hadron/C12_12000.mac is its macro.

The Geant4 column differs from V232's (279.007, 600.455, 664.032, 4.93621) by 0.2-1.3 sigma: the
same QBBC on another run's random stream. alpha_840 stays where V232 put it, in the ion-inelastic
chain.

## P29: FTFP's ion arm re-measured with the de-excited residual (2026-11-17)

README open question 8 (docs/RISK.md V236) said the port's FTFP ion arm left 25-39% fewer
secondaries than QBBC's at the heavy corner of the ion grid. Re-measured on V236's own instrument
(`ref/dump/dump_ion_arm.cc`, `tests/test_ion_arm.cu`), with the residual de-excitation P28 had
already wired into the hand-over, the mean final state is inside 1 sigma of QBBC's at all five
points (Fe56 on Pb207 at 20 GeV/n: 259.2 against 256.5, where it was 191.2) and 171 per-species
comparisons are inside 2.7 sigma (V272). No line of the engine changed, so the four ion rows are
V271's to the digit, on the same build (V273):

| beam | events | port before (P25) | port after (P29) | Geant4 QBBC | after vs QBBC |
|---|--:|--:|--:|--:|--:|
| deuteron 2000 MeV | 100,000 | 278.805 ± 1.401 nGy | 278.805 ± 1.401 | 280.883 ± 1.421 | -0.74%, -1.0 σ |
| He3 3000 MeV | 100,000 | 601.968 ± 1.970 nGy | 601.968 ± 1.970 | 602.208 ± 1.973 | -0.04%, -0.1 σ |
| alpha 4000 MeV | 100,000 | 661.034 ± 2.193 nGy | 661.034 ± 2.193 | 663.423 ± 2.204 | -0.36%, -0.8 σ |
| alpha 840 MeV | 300,000 | 4.89448 ± 0.00913 µGy | 4.89448 ± 0.00913 | 4.93231 ± 0.00917 | -0.77%, -2.9 σ |

None of these primaries reaches FTFP's ion arm (QBBC starts it at 3 GeV per nucleon; these are 1
GeV per nucleon and below), so no row could move. alpha_840's -2.9 sigma is the light-ion
reaction's, not FTFP's. The refusal ledgers are unchanged (58/57/76 secondaries with no PDG row,
alpha_840 none). A B1 row that runs FTFP's ion arm needs a GenericIon primary above 3 GeV per
nucleon, which the port's gun cannot fire yet (V267).

## P30: a GenericIon primary - the first rows above the light ions (2026-11-18)

P30 gives the gun a nuclide: `/gun/particle ion` + `/gun/ion Z A [Q]` as G4ParticleGunMessenger
defines them, the definition G4IonTable::GetIon would make, and the nuclide carried onto the track
by the seeding (`Primary::ion_za`). A C12 seeded as a primary is the C12 a fragmentation makes,
to the bit - slot, first step, range, dE/dx and both interaction lengths in water, bone, air and
Al (docs/RISK.md V274-V275). The three rows, this branch's engine (all 27 units rebuilt),
`G4GPU_HADRONIC_STAGE=final`, the default live-track count, the Titan V alone, "1.02 GB of
12.00 GB left" on every run; Geant4 is ref/b1ion (exampleB1 serial, QBBC as it ships) on the same
macros - ref/b1ion/C12_12000.mac, Fe56_56000.mac (1 GeV/n) and C12_48000.mac (4 GeV/n):

| beam | events | port, P30 | port, both defects mended (experiment) | Geant4 QBBC | experiment vs QBBC |
|---|--:|--:|--:|--:|--:|
| C12 12000 MeV | 50,000 | 1.17596 µGy ± 5.85 nGy (-26.1%, -47.8 σ) | 1.5713 µGy ± 6.33 nGy | 1.59042 ± 6.39 nGy | -1.20%, -2.1 σ |
| C12 48000 MeV | 20,000 | 2,000-event probe: 200.988 nGy ± 24.8, 417 interactions refused | 717.252 nGy ± 4.11 | 714.608 ± 4.10 | +0.37%, +0.5 σ |
| Fe56 56000 MeV | 20,000 | 2,000-event probe: 3.88 pGy, 835 refused, 4,075 tracks abandoned | 12.3686 µGy ± 106.6 nGy | 12.6159 ± 107.3 nGy | -1.96%, -1.6 σ |

**The seeded primary is right and its first interaction is not.** With ion-inelastic off on both
sides C12 at 12 GeV agrees to -0.6 σ (471.939 ± 3.513 against 474.960 ± 3.508 nGy over 10,000).
What parts them is two defects outside the gun (V276). The INTERACTION KERNEL builds a nucleus's
projectile with G4GenericIon's placeholder charge 1 and PDG code, and the light-ion reaction takes
Z from that charge: a C12 interacts as (A 12, Z 1), its spectator fragments come apart into
neutrons (3,501 MeV of A > 4 fragment energy an event becomes 12 on O16), which is the 12 GeV
row's deficit; and at 4 GeV/n on hydrogen and for Fe56 on everything, every event fails
`CheckResult` by 1-2.3 GeV, so the interaction is refused after 100 attempts and the 47-56 GeV
ion is deposited where it stood - the 48 GeV row's excess. The DRAIN LOOP abandons a track past
1,000 iterations, and a Fe56 at 1 GeV/n takes about 3,400 steps (Geant4: 3,593 real-ion steps an
event on this beam), so no Fe56 reaches the bone. Neither file is P30's; both were mended in an
uncommitted experiment (charge Z and the nuclear PDG code from `ion_za`; the limit at 20,000),
which is the fourth column. With them the 48 GeV row - the first B1 beam whose primary reaches
FTFP's ion arm, one interaction in three in the 3-6 GeV/n transition - is inside half a sigma,
and the galactic-cosmic-ray workhorse is inside 1.6.

The 20,000-event rows were not run on P30's own code: the probes show their numbers are the
disposal's and the abandonment's (the Fe56 probe ran at 0.49 events/s, each refused interaction
running the light-ion reaction 100 times). The ledgers otherwise carry what every hadron row
carries: inelastic secondaries with no PDG row (eta/eta' and light anti-nuclei, V240) and the
per-step ion delta-ray refusal for nuclides G4ENSDFSTATE has no ground row for (V260). The gamma
gate is to the digit (`exampleB1 -n 2000000`, 1.10452 σ).

**The official rows (the lead, 2026-11-18, docs/RISK.md V277).** Both defects fixed in the tree
(commit 1645ebd: the projectile's code and charge from `ion_za`; the bound at 20,000), gate ba72's
`exampleB1` (104 tests, every dose gate at main's digits), the same macros, conditions and card;
the rows ran beside ba72's extras compile under `out\gpu.lock`. Each is the experiment's number
to the digit, as a keyed generator and an identical fix require. Nothing abandoned (the Fe56
batch drains at 10,030 iterations), nothing paged; ledgers: 81, 1,241 and 60 inelastic
secondaries with no ParticleType row (V240), none refused otherwise.

| beam | events | port (V277) | Geant4 QBBC | port vs QBBC | run |
|---|--:|--:|--:|--:|--:|
| C12 12000 MeV | 50,000 | 1.5713 µGy ± 6.33 nGy | 1.59042 µGy ± 6.39 nGy | -1.20%, -2.1 σ | 7 min 17 s, 114.4 events/s |
| C12 48000 MeV | 20,000 | 717.252 nGy ± 4.11 | 714.608 nGy ± 4.10 | +0.37%, +0.5 σ | 4 min 51 s, 68.7 events/s |
| Fe56 56000 MeV | 20,000 | 12.3686 µGy ± 106.6 nGy | 12.6159 µGy ± 107.3 nGy | -1.96%, -1.6 σ | 52 min 46 s, 6.32 events/s |

The 12 GeV row's -1.20% is inside the band and outside its own 2.1 σ; at 0.4% statistics a side
it cannot tell a 1% effect from a draw. P31 ran that 200,000-event pair (its section, V282):
6.35997 +/- 0.01273 uGy against Geant4's 6.35774 +/- 0.01275, +0.035% and +0.12 sigma - a draw.

## P31: the eta and the eta' on tracks (2026-11-18)

The gap P28 left (V266): the three FTFP beams sat below QBBC as it ships by what the eta and eta'
carry in Geant4's own dose, because the port booked every one at emission ("no ParticleType
row") and lost its kinetic energy and its rest mass. P31 named the group with a tape on main's
engine - the eta and the eta' and nothing else, on every hadron and ion row (docs/RISK.md V278) -
and made both tracks of the neutral group kernel with G4Decay alone, the eta_prime's table with
G4VDecayChannel::DynamicalMass under it, and its rho0 and omega daughters decayed as 11.1.1
decays them (V279, V280). This branch, all 27 engine units rebuilt, `G4GPU_HADRONIC_STAGE=final`,
the default live-track count, the Titan V alone, "1.01 GB of 12.00 GB left" on every run:

| beam | events | port before (main) | port after | G4 QBBC as it ships | after vs QBBC | "no row" before -> after |
|---|--:|--:|--:|--:|--:|--:|
| anti_proton 1000 MeV | 200,000 | 595.213 nGy +/- 2.488 | 622.679 +/- 2.583 | 623.26 +/- 2.586 | -0.09%, -0.16 sigma | 18,926 -> 0 |
| proton 10 GeV | 500,000 | 2.11791 uGy +/- 6.14 nGy | 2.15246 +/- 6.21 | 2.14589 +/- 6.21 | +0.31%, +0.75 sigma | 17,621 -> 0 |
| pi+ 10 GeV | 500,000 | 1.62469 uGy +/- 4.41 nGy | 1.67198 +/- 4.53 | 1.67928 +/- 4.55 | -0.43%, -1.14 sigma | 21,254 -> 0 |
| C12 12000 MeV | 50,000 | 1.5713 uGy +/- 6.33 nGy | 1.57139 +/- 6.33 | 1.59042 +/- 6.39 | -1.20%, -2.1 sigma | 81 -> 0 |
| C12 12000 MeV | 200,000 | - | 6.35997 uGy +/- 12.73 nGy | 6.35774 +/- 12.75 | **+0.035%, +0.12 sigma** | 0 |
| C12 48000 MeV | 20,000 | 717.252 nGy +/- 4.11 | 718.831 +/- 4.12 | 714.608 +/- 4.10 | +0.59%, +0.73 sigma | 1,241 -> 0 |
| proton 1000 MeV | 200,000 | 391.883 nGy +/- 1.338 | 391.931 +/- 1.339 | 391.654 +/- 1.337 | +0.07%, +0.15 sigma | 39 -> 0 |

**All three FTFP beams are inside 1.2 sigma of QBBC as it ships, nothing dropped on either
side.** Each moved up by what V266 measured the eta and eta' to be in Geant4's dose (+4.61%,
+1.63%, +2.91% against 5.2%, 1.1%, 2.5%).

**The 200,000-event C12 pair** that V277 asked for (Geant4: ref/b1ion's serial exampleB1, 628 s;
port 1,541 s): +0.12 sigma at 0.2% a side. The 50,000-event row's -1.20% (-2.1 sigma) was a draw.

**proton_1000 moves**, by 0.04 of its sigma: its 1 GeV cascades make 39 etas (resonance decays
below FTFP's window, V278), tracks now. **The B1 photon gate is to the digit:** exampleB1
-n 2000000, 426.028 pGy, 1.10452 sigma.

## P27: the acceptance sweep, 2026-11-21

Every species the port's gun fires, 100 MeV to 10 GeV (per nucleon for a nucleus) and - by the
user's order of 2026-11-21 - the low end down to 10 keV, with B1's scoring trapezoid in water, bone,
air, aluminium, polyethylene and lead, the port against Geant4 11.1.1's QBBC as it ships, both
sides timed. docs/RISK.md V336 (the plan, the two commands, the counts), V337 (tiers 1 and 3), V338
(tier 2), V339 (the tables), V340 (closed), V341 (tier 4). Every row of every tier is in
`docs/sweep/p27/tier<N>.md` and every run of both sides in `docs/sweep/p27/runs.csv`; the driver is
`tools/p27_sweep.ps1`.

**How it ran.** The port: the gate ba75's engine (integ/p42), examples/B1 relinked with the two
commands, on the Titan V, `G4GPU_HADRONIC_STAGE=final`, every other `G4GPU_` variable unset, the
default live-track count, `out\gpu.lock` per run; each row's count doubled until events/s rose by no
more than 3% (the user's rule 1), from its class's saturated count. Geant4: Geant4's own B1 sources
built with the same two commands (`ref/b1mat`), ten workers for every row (events / Real) and one
serial core at one energy per species and material (events / User), each run twice in one process
so that the start-up inside the timer is measured (the user's rule 2: under 5% of User on every
row; it is ~0). Doses are compared PER EVENT (B1 prints the dose cumulated over a run). Neither side
ran beside the other.

**The two commands** (the only code; the shipped default proved untouched on build_all's four
exampleB1 gates, the twelve beams of this file's first sweep, and Geant4's ref10k and a 1 GeV proton
beam, to every digit): `/B1/det/material <NIST name>` - Shape2's material, before /run/initialize;
`/B1/gun/z <length>` - the gun's z plane, for tier 4 at 39.999 mm, 1 um upstream of the trapezoid
(z = +40 to +100 mm), so that a keV photon or a MeV proton reaches it.

| tier | rows | compared | inside 3 sigma | outside |
|---|--:|--:|--:|--:|
| 1: 21 species x 100 MeV-10 GeV x water, bone | 210 | 210 | 199 | 11 |
| 3: the other 23 species the gun fires, 1 GeV x water, bone | 46 | 46 | 43 | 3 |
| 4: the low end (10 keV-100 MeV), the gun at the trapezoid | 194 | 185 | 172 | 13 |
| 2: 21 species x 300 MeV, 1, 10 GeV x air, Al, PE, lead | 252 | 189 | 135 | 54 |
| all | 702 | 630 | 549 | 81 |

**What is outside, and what it is** (V340 has the list with every row):
- **Lead could not be run** (72 rows): the port's photoelectric reader held 12 shells and Pb has 24
  (`kPeMaxShells`, reported as "data not found"). **Since P43 it runs** - the lead rows are in the
  P43 subsection below: 70 of 72 have a port dose, 55 of them inside 3 sigma.
- **Hadronic dose in a gas is low**: every hadron and nucleus beam in an air trapezoid -3% to -15%,
  neutrons -16% to -26% (and -85% at 1 MeV, in air, oxygen and nitrogen gas alike), while photons,
  electrons and directly-fired protons and alphas in air agree. Suspected: the slow charged
  secondaries' transport across a dense-to-gas boundary. **Fixed by P44** (below).
- **A nucleus at 1 MeV/n is deposited where it starts** (C12, Fe56 at 1 MeV/n fired 1 um from the
  trapezoid: one step, nothing in the trapezoid); at 1.5 MeV/n, or started inside, it agrees.
  **FIXED by P45 (V342-V344):** `step_hadron` deposited any nucleus whose residual range was under
  10 um where it stood, a floor Geant4 does not have (Fe56 at 1 MeV/n has 6.4 um, C12 9.3 um). A
  GenericIon is now stepped at any range, as `G4VEnergyLossProcess` steps it, and the four rows read
  C12 water -0.09% (-0.4 sigma), bone +0.02% (+0.1), Fe56 water +0.04% (+0.1), bone +0.07% (+0.6);
  every other C12/Fe56 row of tiers 1 and 4 and the light ions at 1 MeV/n inside 1.9 sigma on the
  same binary (docs/sweep/p27/p45/). With them, 553 of the 630 compared rows are inside 3 sigma.
- **Muons at 3 and 10 GeV**: -0.3% and -0.6% in every material (up to -10 sigma).
- **e+- at 100 keV in air**: -1.5% and -1.7%. **Fixed by P44** (below).
- **The triton at 100 MeV/n**: -1.4% (a Bragg peak inside the trapezoid).
- **Fe56 10 GeV/n in Al at 200,000 events**: 5.8M tracks abandoned at the drain loop's bound (the
  100,000-event run agrees to 0.09%).
- At the 3-4 sigma edge, one material each: kaon- 100 MeV, kaon0L, omega-, anti_xi0, the neutron at
  300 MeV in Al and at 10 MeV in bone, and five low-end rows at +-0.2-0.3%.

Everything else - photons from 10 keV to 10 GeV, electrons from 100 keV to 10 GeV, protons, pions,
kaons, antiprotons, neutrons and anti-neutrons, the light ions and C12/O16/Si28/Fe56 at every energy
in water, bone, aluminium and polyethylene, the strange species and anti-nuclei - is inside 3
sigma at 0.01-1% statistics a side.

**The air rows after P44 (2026-11-23, docs/RISK.md V350-V353, docs/sweep/p44/air.md).** The gas
deficit had two causes, both in the port: a 10 um residual-range guard that deposited slow protons,
nuclei and electrons where they were born - in a gas cavity's water wall, where Geant4's 1 MeV
neutrons make 51,552 recoil protons per 4M events that cross into the air (11.1.1's neutron general
process charges the gas step at the water's mean free path, so the neutron interacts at the wall) -
and the e+- delta-ray and brems rates drawn at the pre-step energy where Geant4 uses its lambda
tables and the integral approach. Both fixed with Geant4's formulas; P27's air rows rerun on the
port against P27's Geant4 rows: tier 2 in air 61 of 63 inside 3 sigma (before 15), the two outside
the 10 GeV muons (-0.5%, the muon's own); tier 4 in air every row inside - the 1 MeV neutron -84.7%
-> +1.4%, 10 MeV -33.7% -> -0.7%, 30 MeV -10.9% -> -0.1%, e- and e+ at 100 keV -1.53% / -1.74% ->
-0.05% / -0.01%. The water and bone rows of the same species did not move beyond statistics.

**The ledgers** are not at zero and every group is named: the ion delta-ray channel per step on
every nucleus row (V260), 1-60 Bertini refusals a run on the hadron rows from ~1 GeV, the charm and
bottom hadrons FTFP makes at 10 GeV/n, one or two at-rest captures on the 100 MeV pi-/kaon- rows,
one or two abandoned tracks on twelve rows.

**Timing** (V339; the port at the first saturated count, Geant4's serial row and its ten-worker
box on the same machine):

| class | beam (trapezoid) | port, saturated | per core | box | x core | x box |
|---|---|--:|--:|--:|--:|--:|
| photons | 1 GeV (bone) | 438,577 | 9,123 | 57,230 | 48.1 | 7.7 |
| photons, low end | 1 MeV (water, gun at the face) | 4,392,360 | 158,712 | 255,316 | 27.7 | 17.2 |
| electrons | 1 GeV (bone) | 139,040 | 3,883 | 27,382 | 35.8 | 5.1 |
| electrons, low end | 1 MeV (water, at the face) | 4,312,980 | 120,090 | 239,875 | 35.9 | 18.0 |
| muons | mu- 1 GeV (bone), after P46 (V348: 480,533 before) | 297,578 | 13,529 | 76,828 | 22.0 | 3.9 |
| protons | 1 GeV (bone) | 55,806 | 4,451 | 30,994 | 12.5 | 1.8 |
| protons, low end | 10 MeV (water, at the face) | 1,496,920 | 119,739 | 239,089 | 12.5 | 6.3 |
| pions | pi+ 1 GeV (bone) | 24,507 | 3,645 | 27,893 | 6.7 | 0.88 |
| kaons | kaon+ 1 GeV (bone) | 34,253 | 5,815 | 38,422 | 5.9 | 0.89 |
| antiprotons | 1 GeV (bone) | 9,200 | 2,546 | 19,378 | 3.6 | 0.47 |
| neutrons | 1 GeV (bone) | 27,233 | 4,615 | 34,528 | 5.9 | 0.79 |
| light ions | alpha 1 GeV/n (bone) | 9,350 | 1,236 | 10,247 | 7.6 | 0.91 |
| light ions | deuteron 1 GeV/n (bone) | 12,967 | 2,290 | 18,361 | 5.7 | 0.71 |
| light ions, low end | alpha 10 MeV/n (water, at the face) | 1,597,510 | 94,250 | 228,464 | 16.9 | 7.0 |
| GCR nuclei | C12 1 GeV/n (bone) | 2,423 | 359 | 2,921 | 6.8 | 0.83 |
| GCR nuclei | Fe56 1 GeV/n (bone) | 530 | 42.5 | 330 | 12.5 | 1.6 |
| GCR nuclei, low end | C12 10 MeV/n (water, at the face) | 1,843,060 | 109,103 | 241,611 | 16.9 | 7.6 |

The electron's 1 GeV rate is at 1,000,000 events: past ~1.6M a 1 GeV electron run stops on the
pool's FATAL at the default live-track count. Geant4's ten-worker box is 7.9x one core on Fe56 (a
worker's event costs 1.25x a serial one) and only 1.6x one core on a 1 MeV photon (its dispatch
costs as much as the event), so the low-end "x box" is against a box that cannot use its cores.

**Saturation, by class:** photons at 2-16M events, muons 4-8M, e+- 2-16M where they run, hadrons
800k-1.6M, light ions 400k-800k, the nuclei 50k-200k, the low end 1.6M-16M. The port's rate past one
batch can fall (proton 10 GeV in bone: 15,063 ev/s at 800,000, 9,589 at 1,600,000), and an EM run of
4M events at the automatic batch, or a hadron run of 3.2M, is refused by the paging guard: EM runs
past 1M took batches of 1M, the one departure from the defaults.

### The muon rows after P46 (2026-11-23)

P27's muon deficit (-0.3% at 3 GeV, -0.6% at 10 GeV, every material, both charges) was the
muon's delta ray drawn from G4BetheBlochModel's rate and spectrum - G4MuBetheBlochModel's
radiative correction missing, -1.42% in the rate at 10 GeV - plus muBrems and muPairProd never
drawn (0.13% of the 10 GeV dose). P46 ported the three final states exactly (RISK V346-V347) and
reran the 38 muon rows against the same Geant4 box rows (V348's table):

| | outside 3 sigma before | after |
|---|--:|--:|
| tier 1: mu+- x 100 MeV-10 GeV x water, bone (20 rows) | 8 (3 and 10 GeV, -4.0 to -9.5) | 0 (worst +3.0, 100 MeV bone) |
| tier 2: mu+- x 300 MeV, 1, 10 GeV x air, Al, PE (18 rows) | 8 (10 GeV every material, -5.9 to -10.0; 300 MeV air) | 2 (300 MeV air, -3.5 and -3.2: the gas, unchanged) |

At 10 GeV the rows read +0.01% to +0.05% where they read -0.60% to -0.74%. The muon rate above 1
GeV is 0.57-0.76x what it was - the pair cross section integrated on every step; mu- 1 GeV in bone
480,533 -> 297,578 ev/s (22.0x one core, 3.9x the box). The rows are in V348.
## P43: lead, and every element to uranium (2026-11-23)

The photoelectric table held 12 shells and refused every element past krypton as "data not found";
it now holds 29 (the most any G4EMLOW 8.2 file holds, Pa and U), and a scene may hold 100 distinct
elements where it was 16 (docs/RISK.md V354-V357). Every element from H to Cf matches Geant4's own
photoelectric and Rayleigh models to 4.4e-16, the shell walk exactly; B1's gates are bit-identical.
Then P27's 72 lead rows, on the port side (Geant4's are P27's), and a uranium scan run on both
sides. The tables are `docs/sweep/p27/lead.md`, every run `docs/sweep/p27/runs_p43.csv`.

| rows | run | inside 3 sigma | outside |
|---|--:|--:|--:|
| tier 2: 21 species x 300 MeV, 1, 10 GeV (per nucleon), lead | 61 of 63 | 48 | 13 |
| tier 4: photons, e-, e+ at 100 keV, 1, 10 MeV from the face, lead | 9 of 9 | 7 | 2 |
| uranium: photons, e- at 100 keV, 1, 10 MeV from the face | 6 of 6 | 4 | 2 |

**What the lead rows say.** Every photon row agrees (100 keV +0.07%, 1 MeV +0.02%, 10 MeV -0.06%,
300 MeV -0.13%, 1 GeV +0.08%), and so do the electrons and positrons above 100 keV, the protons,
antiprotons, anti-neutrons, pi+, the light ions and the four nuclei at every energy (Fe56 +2.7%,
-0.7%, -1.2%). Outside, and none of it the photoelectric table:
- **e- at 100 keV from the face: +5.6% in lead, +15.6% in uranium** (e+ +0.5%); at 1 and 10 MeV
  the same electrons agree to 0.1%. A slow electron entering a high-Z volume - the EM owner's.
- **muons at 10 GeV -3.1%** (-0.6% in water): radiative losses, Z^2 - P46's.
- **kaons +0.6% to +6.3%**: hundreds of Bertini refusals a run, disposed of inside the trapezoid.
- **neutrons +2.3% to +3.7%, pi- 300 MeV +1.3%, d 1 GeV/n +2.0%, t 300 MeV/n +1.1%**: not diagnosed.
- **Engine limits, no physics:** the 10 GeV photon and electron hit the pool FATAL at every count
  down to 125,000 (no port dose); the drain loop's 20,000-iteration bound abandons the whole pool on
  the neutron rows past 800,000 events and on He3 at 10 GeV/n.

The port's lead rates are in lead.md but not in README's table: they ran beside other packages'
compiles and sweeps.

## P59: the sweep rerun on the landed tree, 2026-12-21/23

P27's 702 rows again, the port side whole on main 3d85f1b (the gate ba78's own exampleB1, with P43 to P46
all in it), against P27's Geant4 rows, which all pass its 5% start-up rule and were reused. One table
on one binary replaces P27's and the four packages' own. docs/RISK.md V358 (the plan), V359 (tiers 1-2),
V360 (tiers 3-4), V361 (the count, the timing), V362 (closed); every row in
`docs/sweep/p27/rerun/tier<N>.md`, every run in `runs.csv`, the sigmas before and after in
`compare.csv`, every run the engine stopped in `engine_refusals.csv`.

| tier | rows | with a dose | inside 3 sigma | outside | before, on the same rows |
|---|--:|--:|--:|--:|---|
| 1: 21 species x 100 MeV-10 GeV x water, bone | 210 | 210 | 206 | 4 | 199 |
| 2: 21 species x 300 MeV, 1, 10 GeV x air, Al, PE | 189 | 189 | 189 | 0 | 135 |
| 2: the same in lead | 63 | 61 | 52 | 9 | 48 |
| 3: the other 23 species, 1 GeV x water, bone | 46 | 46 | 44 | 2 | 43 |
| 4: the low end, the gun at the trapezoid | 185 | 185 | 182 | 3 | 172 |
| 4: photons and e+- in lead | 9 | 9 | 9 | 0 | 7 |
| all | 702 | 700 | 682 | 18 | 604 |

**The 18 outside** (port - QBBC, sigma now, sigma before):

| row | diff | now | before | package |
|---|--:|--:|--:|---|
| kaon- 1 GeV, lead | +6.33% | +15.2 | +15.1 | P58 |
| kaon- 300 MeV, lead | +4.06% | +12.9 | +12.8 | P58 |
| kaon+ 1 GeV, lead | +4.33% | +12.5 | +12.4 | P58 |
| triton 100 MeV/n, water | -1.51% | -7.2 | -7.2 | the triton range |
| triton 100 MeV/n, bone | -1.41% | -6.9 | -6.8 | the triton range |
| neutron 10 MeV, bone, at the face | +1.07% | +6.1 | +6.8 | the neutron +1.2-1.6% rows |
| neutron 300 MeV, lead | +2.63% | +5.5 | +7.8 | P58 |
| pi- 300 MeV, lead | +1.30% | +5.2 | +5.2 | P58 |
| kaon+ 300 MeV, lead | +0.61% | +4.1 | +4.2 | P58 |
| deuteron 1 GeV/n, lead | +1.90% | +3.7 | +3.9 | P58 |
| kaon+ 100 MeV, water, at the face | +0.31% | +3.7 | +3.6 | P58 |
| triton 300 MeV/n, lead | +1.02% | +3.6 | +3.7 | P58 |
| anti_xi0 1 GeV, water | -1.13% | -3.3 | -3.4 | none: -1.6 on new seeds (below) |
| kaon- 100 MeV, water | +1.99% | +3.1 | +3.3 | P58 |
| omega- 1 GeV, bone | +0.80% | +3.1 | +3.3 | new: +7.7 on new seeds (below) |
| mu- 100 MeV, bone | +0.28% | +3.1 | +2.7 | P52 |
| deuteron 100 MeV/n, water, at the face | +0.30% | +3.0 | +3.0 | the triton range |
| mu- 300 MeV, lead | +0.19% | +3.0 | +1.7 | P52 |

No cause is established for any of them; the package is where to look. Three things the table hides:
- **Lead's hadron dose is high in general**, 27 of the 30 rows from pi+ to the triton: +0.79 +- 0.14%, +1.90 +- 0.22%
  and +1.00 +- 0.45% at 300 MeV, 1 and 10 GeV, weighted (the errors corrected by V1091; V359 had +- 0.08, 0.14, 0.29), so 10 GeV is
  2.2 sigma. Aluminium and polyethylene average zero within 0.11 to 0.17%; V359 has every row.
- **The kaons in lead are not Bertini's refusals**, as V356 and the P43 section above say: the refused
  energy is 0.1 to 4% of the excess.
- **"Before" and "after" share one seed** and one Geant4 row, so a sigma that did not move is not a
  second measurement of the miss (V359). Repeated on new seeds on both sides, omega- in bone
  stands (+0.52%, +7.7 sigma; new) and anti_xi0 in water does not (-0.17%, -1.6) (V360). One of the eight new port
  runs printed a NaN dose with exit code 0 (V360).

**No dose:** the 10 GeV photon and electron in lead, the pool FATAL at every count (P49). With
`G4GPU_BATCH=10000` and `G4GPU_LIVE_PER_EVENT=600`, a test outside the count, both run and agree (+0.36%,
+0.9 sigma; +0.24%, +0.7 sigma), and e- 1 GeV in lead gives its default dose to the digit at a third
of the rate (V362). Four rows stand on a smaller count because the drain loop's bound abandoned the larger one.

**The electron at 100 keV into lead agrees now** (+5.6% and +66 sigma in P43, +0.02% here; e+ +0.5% ->
+0.06%): P44's fix, which P43's binary did not have. Uranium has not been rerun.

**Timing**, on a machine with nothing else running (P27's method, P27's Geant4 rows):

| class | beam (trapezoid) | port, saturated | per core | box | x core | x box |
|---|---|--:|--:|--:|--:|--:|
| photons | 1 GeV (bone) | 451,959 | 9,123 | 57,230 | 49.5 | 7.9 |
| photons, low end | 1 MeV (water, gun at the face) | 4,192,030 | 158,712 | 255,316 | 26.4 | 16.4 |
| electrons | 1 GeV (bone) | 139,461 | 3,883 | 27,382 | 35.9 | 5.1 |
| electrons, low end | 1 MeV (water, at the face) | 4,320,200 | 120,090 | 239,875 | 36.0 | 18.0 |
| muons | mu- 1 GeV (bone) | 297,665 | 13,529 | 76,828 | 22.0 | 3.9 |
| protons | 1 GeV (bone) | 55,018 | 4,451 | 30,994 | 12.4 | 1.8 |
| protons, low end | 10 MeV (water, at the face) | 1,472,200 | 119,739 | 239,089 | 12.3 | 6.2 |
| pions | pi+ 1 GeV (bone) | 23,945 | 3,645 | 27,893 | 6.6 | 0.86 |
| kaons | kaon+ 1 GeV (bone) | 34,562 | 5,815 | 38,422 | 5.9 | 0.90 |
| antiprotons | 1 GeV (bone) | 9,126 | 2,546 | 19,378 | 3.6 | 0.47 |
| neutrons | 1 GeV (bone) | 27,580 | 4,615 | 34,528 | 6.0 | 0.80 |
| light ions | alpha 1 GeV/n (bone) | 9,407 | 1,236 | 10,247 | 7.6 | 0.92 |
| light ions | deuteron 1 GeV/n (bone) | 13,039 | 2,290 | 18,361 | 5.7 | 0.71 |
| light ions, low end | alpha 10 MeV/n (water, at the face) | 1,633,870 | 94,250 | 228,464 | 17.3 | 7.2 |
| GCR nuclei | C12 1 GeV/n (bone) | 2,387 | 359 | 2,921 | 6.7 | 0.82 |
| GCR nuclei | Fe56 1 GeV/n (bone) | 525 | 42.5 | 330 | 12.4 | 1.6 |
| GCR nuclei, low end | C12 10 MeV/n (water, at the face) | 1,772,220 | 109,103 | 241,611 | 16.2 | 7.3 |

Only the muon's class moved from P27: 0.62x at 1 GeV in bone, P46's pair-production integral on every step.
