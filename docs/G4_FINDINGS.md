# Faults found in Geant4 itself

What this port found in Geant4 while matching it. The port reproduces each one but numbers 25 and 30, because the standard is Geant4
as it is. One entry a fault: versions, class and line, what happens, size, how to see it with Geant4 alone.
The reproducers are `ref/findings/findings.cc`, built with CMake against any Geant4 install. "Run" means that
the program was run on that version; "read" that only its source was compared.

| # | class | versions | effect |
|---|---|---|---|
| 1 | `G4UnstableFragmentBreakUp` | 11.1.1 run, 11.4.2 same file, 11.5.0 run | momentum not conserved: 1.4 MeV/c in the example; in 11.5.0 12.5 MeV/c and 10 keV |
| 2 | `G4BinaryCascade` | 11.1.1 and 11.5.0 run, 11.4.2 read | 3 in 10,000 interactions of 800 MeV protons on C12 gain 230 MeV |
| 23 | `G4NistManager::ConstructNewIdealGasMaterial` | 11.1.1 and 11.5.0 run, 11.4.2 read | every gas made by it has 93.15% of its density |
| 25 | `G4Hype` | 11.1.1 run, 11.4.2 read; not in 11.5.0 (run) | a ray in the bore passes the wall: 2% of them with stereo angles of 5 and 20 degrees |
| 26 | `G4RegularNavigation`, `G4PhantomParameterisation` | 11.1.1 and 11.5.0 run, 11.4.2 read | electrons in a phantom of equal cells: 2% too much energy in it, 27% too little behind it |
| 27 | `G4VEnergyLossProcess`, `G4LossTableBuilder` | 11.1.1 and 11.5.0 run, 11.4.2 read | protons in cells of 1 to 3 mm stop 0.2 to 0.8 mm deeper than in one box, and there up to 0.7 mm too deep |
| 28 | `G4PhantomParameterisation` | 11.1.1 and 11.5.0 run, 11.4.2 read | cells below 1.41 mm: tracks stand still ten steps at a wall, and some runs do not end |
| 29 | `G4VEnergyLossProcess`, `G4EmTableUtil` | 11.1.1 and 11.5.0 run | too few delta rays just above their threshold; protons of 230 MeV stop 0.2 mm too deep for it |
| 30 | `G4Sphere` | 11.1.1 and 11.5.0 run | a half sphere: a third of what comes at its flat face goes through it, of a parallel beam all or nothing |

## 1. A forced decay of an unbound residual rebuilds its momentum

`G4UnstableFragmentBreakUp::BreakUpChain`, G4UnstableFragmentBreakUp.cc:152-163 (11.1.1), :188-198 (11.5.0).

A residual that no channel can take is made to decay all the same if it is short of a threshold by little: 5 keV
in 11.1.1, 0.5 MeV in 11.5.0. The code raises the mass to the threshold and then sets the momentum to
sqrt(e^2 - mass^2). For a slow residual that difference is not the momentum it had. In 11.1.1 the energy is
raised only if it is below the threshold plus 10 eV; in 11.5.0 it is always raised by the shortfall plus 10 keV
and the mass by 5 keV less, so 5 keV of kinetic energy, 14.5 MeV/c for A = 22, is given to a residual that had almost none.

`findings unbound`: Al22 in its ground state, 0.343 keV short of p + Mg21.

| recoil before, MeV/c | 11.1.1: energy, momentum gained | 11.5.0 |
|--:|--:|--:|
| 2.003 | +0.26 keV, -1.363 MeV/c | +10.3 keV, +12.456 MeV/c |
| 20 | 0, -0.355 | +10.3 keV, +4.598 |
| 200 | 0, -0.035 | +10.3 keV, +0.512 |

The recoil of 2.003 MeV/c is a real event: 800 MeV neutron on Al27, after two photons; boosted to the
laboratory it is 0.047 MeV too heavy (docs/RISK.md V1049). One such event in 1.96 million was seen.

## 2. A destroyed nucleus whose products have too much energy is left as it is

`G4BinaryCascade::FillVoidNucleusProducts`, G4BinaryCascade.cc:3005 (11.1.1), :3053 (11.5.0).

When the cascade has knocked out every proton, the energy left for the remaining neutrons,
`Ekinetic = beam + nucleus - products - neutrons`, can be negative. The function then scales the products'
kinetic energies down, but only `if (std::abs(Ekinetic) < 20*perCent*TotalEkin)`. Otherwise `correction` stays 1
and the neutrons still get 0.1 to 5.1 MeV. A debug build prints "fail correction"; a normal one says nothing.

`findings void 100000`, 800 MeV protons on C12:

| version | off by more than 1 MeV | mean | largest |
|---|--:|--:|--:|
| 11.1.1 | 35 of 100,000 | +231 MeV | +400 MeV |
| 11.5.0 | 33 of 100,000 | +233 MeV | +318 MeV |

Every other interaction balances to 1 eV. The mean energy after an interaction is 0.05 to 0.11 MeV too high for
p, n, pi+ and pi- at 800 MeV on carbon. None was seen in 20,000 protons on oxygen or 20,000 neutrons on
aluminium at 800 MeV.

## 23. An ideal gas made by G4NistManager is 6.9% too thin

`G4NistMaterialBuilder::ConstructNewIdealGasMaterial`, G4NistMaterialBuilder.cc:434-442 (11.1.1), :400-408 (11.4.2), :451-460 (11.5.0).

The mass of a molecule is added up as `atoms * GetAtomicMassAmu(Z) * CLHEP::amu_c2`, in MeV, and divided by `Avogadro * k_Boltzmann * temp / pres`; `AddMaterial` then takes the
result for g/cm3. In place of the mass of a mole in gram there is its number in GeV, so every gas is 931.494/1000 of the density that the gas law gives. `amu / g` instead of
`amu_c2`, and no `Avogadro`, would be right.

`gas` (`ref/findings/gas.cc`), 293.15 K and 1 atm, the same digits in 11.1.1 and 11.5.0:

| gas | made, mg/cm3 | gas law | the NIST entry |
|---|--:|--:|--:|
| N2 | 1.08478 | 1.16456 | 1.16520 |
| Ar | 1.54691 | 1.66067 | 1.66201 |
| CH4 | 0.62122 | 0.66691 | 0.66715 |
| CO2 | 1.70419 | 1.82953 | 1.84212 |

Only this one function is concerned, not `ConstructNewGasMaterial` or the NIST gases. A detector filled with such a gas gets 6.9% too little energy and too few interactions. In Geant4's own examples TestEm8 calls
it. A program can give the density itself, with `ConstructNewMaterial`.

## 25. A ray in the bore of a G4Hype can pass its wall

`G4Hype::DistanceToIn(p, v)`, G4Hype.cc:583 (11.1.1), :673 (11.4.2). 11.5.0 has the correction.

A hit on the inner surface is dropped if the ray does not go outwards there, by the surface's normal. The normal is taken with the stereo angle of the outer surface. When the outer angle
is the larger one, a ray that runs outwards along the axis has the wrong sign, the function returns infinity or the outer wall, and the track goes on through the solid as if it were not there.
With `tanInnerStereo2` in place of `tanOuterStereo2`, as 11.5.0 has it, it is right.

`hype_bore` (`ref/findings/hype_bore.cc`), a million rays from the bore that meet the inner wall (inner radius 10 mm and 5 degrees, half length 40 mm):

| outer stereo angle | 11.1.1 miss the wall | 11.5.0 |
|--:|--:|--:|
| 5 | 0 | 0 |
| 7 | 0 | 0 |
| 10 | 197 | 0 |
| 20 | 20,788 | 0 |

Nothing is concerned but a G4Hype with a bore and with angles that differ. The port does not copy this one: its rays end at the wall. One recorded step of 19,590 shows the difference (docs/RISK.md V1270).

## 26. Electrons in a phantom that skips equal materials have no displacement

`G4RegularNavigation::ComputeStepSkippingEqualMaterials`, G4RegularNavigation.cc:119 (11.1.1), :116 (11.4.2), :94 (11.5.0), with `G4VMultipleScattering::AlongStepDoIt`,
G4VMultipleScattering.cc:339, :338, :372.

`G4PhantomParameterisation` has `SkipEqualMaterials` true by default: a step passes the walls between cells of equal material. At its end multiple scattering moves the track sideways, by no more than the
safety there, and asks the navigator for it. The navigator's history still names the cell in which the step began. Seen from that cell the point is outside, `G4Box::DistanceToOut(p)` gives 0, and
the displacement is dropped. Only a step that ends in its first cell keeps it.

`phantom` (`ref/findings/phantom.cc`), e- of 20 MeV on 80 x 80 x 100 mm of water in cells of 2 mm, and 50 mm of water behind it, 40,000 events, MeV an electron in the cells / behind them:

| | 11.1.1 | 11.5.0 |
|---|--:|--:|
| one `G4Box` | 17.262 / 0.947 | 17.291 / 0.922 |
| the cells without the regular structure | 17.320 / 0.886 | 17.322 / 0.892 |
| regular structure, `SetSkipEqualMaterials(false)` | 17.320 / 0.896 | 17.294 / 0.893 |
| **regular structure as it comes** | **17.671 / 0.647** | **17.657 / 0.663** |

Errors +- 0.016 / 0.010. 2% too much in the phantom and 27% too little behind it. With `/process/msc/LateralDisplacement false` (`phantom box 40000 102 nodisp`, 11.1.1) the box gives the same as the default does,
17.642 / 0.658. In 11.4.2 the code is the same; it was read, not run. Photons of 6 MeV: no difference seen (0.6%). Protons of 150 MeV: the default agrees with the box (docs/RISK.md V1244).

Setting `SetSkipEqualMaterials(false)` avoids it, as the DICOM example does. To ask for the safety of the cell the step ends in would not be enough either: the displacement of the whole step is then cut to
half a cell at most.

*In 11.1.1 there is a second fault with the same default.* The kernel gives a regular structure `G4ScoreSplittingProcess`, which hands a step's energy to the detector of each cell. For a step without a deposit
`G4EnergySplitter` divides 0 by 0 (G4EnergySplitter.cc:232), and hits come with a deposit that is no number: 914,367 in the 40,000 events above. 11.4.2 returns first (:64), 11.5.0 gives none.

The port ends the step of a charged particle at each wall and has neither fault.

## 27. The depth at which protons stop depends on the length of their steps, by up to 1.4 mm

`G4VEnergyLossProcess::AlongStepDoIt`, G4VEnergyLossProcess.cc:826-836 (11.1.1), :823-828 (11.4.2), :954-972 (11.5.0), and `G4LossTableBuilder::BuildInverseRangeTable`, G4LossTableBuilder.cc:263
(11.1.1), :261 (11.4.2), :287 (11.5.0). Run in 11.1.1 and 11.5.0, which give the same for protons to every printed digit; read in 11.4.2.

A cell wall or a step limit makes a proton go deeper, although nothing of the matter has changed. Two causes:

(a) *The energy from the range is not the inverse of the range.* A step that loses more than 1% of the energy (`linLossLimit`) takes its loss from the tables: E - E(R(E) - s). R(E) is a cubic spline
through 7 points per decade, and E(R) is another cubic spline through the same points. Between the points E(R(E)) is not E. For protons in water it is 10.7 keV too much in the mean over 20 to 250 MeV,
and 41 keV at most. Every such step gives that much back to the proton.
(b) *A step that loses less than 1%* takes s * dE/dx(E) with dE/dx where the step begins. Down the step dE/dx grows, so the loss is too small.

*One proton.* `proton_range track` (`ref/findings/proton_range.cc`, seconds) lets Geant4 track one proton through water with nothing but its mean loss: no delta rays, straggling, scattering or reactions.
The rule worked out by hand from Geant4's own tables gives the same depth to all printed digits, 0.001 mm, in every case. Depth beyond the integral of dE/dx, mm:

| longest step | none | 5 mm | 3 mm | 2 mm | 1 mm | 0.2 mm | 0.02 mm |
|---|--:|--:|--:|--:|--:|--:|--:|
| 70 MeV, 41 mm | 0.040 | 0.052 | 0.079 | 0.115 | 0.230 | 0.143 | 0.025 |
| 100 MeV, 78 mm | 0.078 | 0.151 | 0.242 | 0.360 | 0.392 | 0.173 | 0.028 |
| 150 MeV, 159 mm | 0.141 | 0.447 | 0.740 | 0.888 | 0.539 | 0.202 | 0.031 |
| 200 MeV, 261 mm | 0.231 | 1.209 | 1.093 | 1.089 | 0.626 | 0.219 | 0.033 |
| 230 MeV, 331 mm | 0.229 | 1.426 | 1.210 | 1.182 | 0.673 | 0.228 | 0.034 |
| 230 MeV, 20 points per decade | 0.003 | 0.143 | 0.397 | 0.426 | 0.362 | 0.144 | 0.025 |
| 230 MeV, 50 points | 0.000 | 0.118 | 0.370 | 0.414 | 0.357 | 0.143 | 0.025 |
| 230 MeV, 50 points and `linLossLimit` 5e-4 | 0.000 | 0.001 | 0.001 | 0.002 | 0.004 | 0.024 | 0.012 |
| 230 MeV, 50 points and `linLossLimit` 1e-6 | 0.000 | 0.001 | 0.001 | 0.002 | 0.004 | 0.021 | **0.206** |
| **230 MeV, 7 points and `linLossLimit` 5e-4** | 0.229 | 1.882 | 3.183 | 4.842 | 10.013 | **38.107** | 4.919 |
| **230 MeV, 7 points and `linLossLimit` 1e-6** | 0.229 | 1.882 | 3.183 | 4.842 | 10.013 | **66.845** | leaves the 600 mm of water |

With 50 points only (b) is left.

*A single thin layer.* The limit must not be too low either, and with 50 points it must be neither 0.01 nor 1e-6. E(R(E)) still misses E by up to 2e-6 of the energy there, and a loss taken from the difference is wrong by that much. A proton of
150 MeV loses 1.8e-6 of its energy in 0.0005 mm of water, and with `linLossLimit` 1e-6 some layers get 11% too little. Of eleven limits from 1e-6 to 3e-3, tried on 746,304 steps of 15 particles in 11 materials, 5e-4 has the smallest error: 0.0037% in the mean square, 0.35% at
most (docs/RISK.md V1245). As released, 11.1.1 has 0.27% and up to 10%: antiprotons of 3.3 MeV in 6 mm of argon, one step.

*Beams.* QBBC as it comes, everything on, cubic cells of `G4PhantomParameterisation` without the skipping of equal cells, 20,000 protons a run, four seeds, errors from their spread, the 1 mm cells with the wall test of no. 28 corrected. Where the dose falls to 80% behind the peak, cells less one box, mm
(the 90% depth moves by the same within 0.1):

| 11.1.1 | 1 mm | 2 mm | 2.5 mm | 3 mm |
|---|--:|--:|--:|--:|
| 100 MeV | +0.343(10) | +0.308(16) | +0.222(13) | +0.165(10) |
| 150 MeV | +0.443(11) | +0.706(12) | +0.728(19) | +0.626(20) |
| 200 MeV | +0.393(27) | +0.839(38) | +0.834(31) | +0.831(44) |
| 230 MeV | +0.290(40) | +0.730(33) | +0.820(45) | +0.769(39) |

11.5.0 with two seeds gives +0.27 at 100 MeV, +0.70 at 150, +0.79 at 200 and +0.70 at 230 MeV for 2 mm. 5 mm cells: +0.269(18) at 150 MeV, +1.088(28) at 200 MeV.


A step limit of 2 mm in the box does the same as cells do, +0.754(14) mm at 150 MeV.

*The box is too deep as well.* Its steps are cut by delta rays. With (a) and (b) cured (below) protons stop 0.09 mm less deep in the box at 100 MeV, 0.31 at 150, 0.50 at 200 and 0.67 at 230, the mean of 20,000 tracks
with delta rays and no reactions; add that to the table for the whole error. It is also why the table is smaller than the depths of one proton without delta rays. With delta rays the tracks give +0.693 +- 0.004 mm for
2 mm steps at 150 MeV, as the beam does. Straggling changes nothing, +0.697 +- 0.017.

*Who has it.* 7 points per decade: `G4EmStandardPhysics` (option 0), so QBBC, FTFP_BERT and QGSP_BIC as they come, and options 1 and 2. 20 points: options 3 and 4, WVI, Livermore, Penelope and LowEP; they have
(b), and of (a) a sixtieth: +0.202(20) mm in 2 mm cells at 150 MeV with option 4. `G4EmStandardPhysicsGS` has 7 in 11.1.1 and 16 in 11.5.0. The step functions of the options do not matter.

*Alphas and ions* have the same tables, and `G4ionIonisation` sets a `linLossLimit` of its own, 0.02 (:85), so (b) counts for more. One alpha of 150 MeV/u goes 0.62 mm too deep with 2 mm steps, one C12 of 290 MeV/u 0.55.
Beams: alphas +0.466(14) mm in 2 mm cells. C12 -0.012(10) mm, no shift, because delta rays cut its steps in the box to 1.4 mm already; both are too deep. With steps of 0.2 mm the box itself ends 0.230(13) mm less deep.

*The other charged particles* read the same code. One particle, everything but the mean loss off, mm deeper than the integral with steps of 2 mm, as they come and with 50 points and `linLossLimit` 5e-4 (1e-6 gives the same digits here):

| | 11.1.1 as it comes | 11.1.1, both lines | 11.5.0 as it comes | 11.5.0, both lines |
|---|--:|--:|--:|--:|
| pi+ 100 MeV, 275 mm | 0.640 | 0.001 | 0.640 | 0.001 |
| K+ 200 MeV, 400 mm | 1.178 | 0.002 | 1.178 | 0.002 |
| deuteron 200 MeV, 155 mm | 0.787 | 0.001 | 0.787 | 0.001 |
| triton 300 MeV, 233 mm | 1.160 | 0.001 | 1.160 | 0.001 |
| mu- 100 MeV, 312 mm | **43.249** | 2.238 | 0.600 | 0.001 |
| pi- 100 MeV, 275 mm | **58.135** | 2.197 | 0.632 | 0.001 |
| antiproton 150 MeV, 159 mm | **206.530** | 1.472 | 0.892 | 0.001 |

The large numbers are another fault, Geant4's problem 2531 (the range table of negative particles, repaired in 11.1.2), which makes R(E) and E(R) of 11.1.1 differ much more. With steps of 1 mm the antiproton gains
what it loses and leaves the water. *For mu-, pi-, K- and antiprotons the two lines are therefore no cure in 11.1.1*: with steps of 0.2 mm they make mu- of 100 MeV worse, 20.8 mm for 14.9. 50 points without the second
line leave 0.79 mm for mu- with steps of 2 mm and 0.18 with 0.2 mm. From 11.1.2 on (11.5.0 run) both lines hold for both signs.

*A nucleus has a third cause.* Its charge depends on its energy. Geant4 holds it over a step at what it is where the step begins, and corrects a step that loses more than 5% to the charge at half its loss (`CorrectionsAlongStep`, G4BetheBlochModel.cc:340 and G4BraggIonModel.cc). So
nuclei stop a little early in long steps, whatever the tables. By the rule, in layers of 0.0003 to 0.1 g/cm2 of six materials from air to lead, mm of water at most: C12 of 150 MeV per nucleon 0.03, Fe56 of 250 0.14, Pb208 of 100 to 250 0.3; in water alone 0.007, 0.03 and 0.05. For the
heaviest it hides part of (a) and (b): Fe56 of 100 MeV per nucleon ends 0.10 mm from the integral as released and 0.11 with both cures. Not repaired here; the port does as Geant4.

*Which depth is right?* PSTAR's CSDA ranges (NISTIR 5330, table 1; those of 150 and 230 MeV from a copy at University College London, whose other values are the report's) are made with a mean excitation energy of
75 eV for water; Geant4's G4_WATER has 78. With 75 eV set the integral of Geant4's dE/dx is PSTAR's to 0.04%; mm:

| | PSTAR | integral, 75 eV | integral, 78 eV |
|---|--:|--:|--:|
| 70 MeV | 40.80 | 40.800 | 41.007 |
| 100 MeV | 77.18 | 77.165 | 77.550 |
| 150 MeV | 157.7 | 157.710 | 158.476 |
| 200 MeV | 259.6 | 259.507 | 260.743 |
| 230 MeV | 329.5 | 329.376 | 330.929 |

So the integral is the right side of the comparison and the steps are not. PSTAR is a calculation too: it does not say which excitation energy is right, and those 3 eV move the range by as much as the steps do.

*Electrons* do not have it: E(R(E)) - E is 0.04 keV at most from 0.1 to 100 MeV, and the path moves by 0.005 mm at most.

*What a user can do*, without a change of code. **Not the second line without the first: with the 7 points it makes the fault far worse, 10 mm in steps of 1 mm at 230 MeV.** `ref/findings/proton_range.mac`, before
`/run/initialize`, run as it stands in 11.1.1 and 11.5.0 (`proton_range track proton_range.mac`); in 11.4.2 the commands have the same names, in 10.7.3 the first is `/process/eLoss/binsPerDecade`:

```
/process/em/binsPerDecade 50
/process/eLoss/linLossLimit 5e-4
/process/em/printParameters
```

For 11.1.1 this holds for positive particles only (see above).
The third prints what was taken: "Number of bins per decade of a table 50" and "Linear loss limit 0.0005". If one of the two is not there, do not run. The depth is then right to 0.024 mm for steps down to 0.02 mm, and
beams in 2 mm cells and in the box agree: +0.036(20) mm at 150 MeV and -0.021(41) at 230 MeV, three seeds (these beams with 1e-6, which in steps of 2 mm is the same to 0.001 mm). The 80% depth in 2 mm cells then lies 0.96 mm and 1.41 mm less deep than with the settings as they come. It does not cure alphas and ions, which keep the 0.02 of `G4ionIonisation` and with it (b). With the 20 points of option 4 the second line alone leaves 0.15 mm with steps of 1 mm and
0.43 mm with 0.2 mm at 230 MeV; both lines are needed there too. What the 50 points cost in time has not been measured.

*The better cure, a physics constructor.* `ref/findings/step_range_physics.hh`, one line in a program: `physicsList->RegisterPhysics(new StepRangePhysics)`. It asks each process itself, so it reaches alphas and ions, leaves
electrons alone, and with `SetSpline(true)` cures problem 2531 of the negative particles in 11.1.1 too. Tracked one by one in 11.1.1 and 11.5.0 with steps from none to 0.02 mm, protons, mu-, pi+, pi-, K+, antiprotons, deuterons
and tritons end within 0.026 mm of the integral. In 11.1.1 and 11.5.0 it works in one thread and in two; the same loop in `main()` after `Initialize()` changes nothing in threads, whose processes are their own
(`step_range_threads.cc`). It leaves no. 29, which `/process/em/binsPerDecade 50` beside it cures.

Beams of 11.1.1 in water, four seeds of 20,000 protons each, less the depth in one block with both; errors 0.01 to 0.05 mm (run with 1e-6 in the constructor, the same in such steps):

| 80% depth, mm too deep | | as released | with `StepRangePhysics` | and the command |
|---|---|--:|--:|--:|
| 100 MeV | one block | +0.08 | 0.00 | 0 |
| | 2 mm cells | +0.39 | +0.01 | +0.01 |
| 150 MeV | one block | +0.29 | +0.08 | 0 |
| | 2 mm cells | +0.99 | +0.12 | +0.05 |
| 200 MeV | one block | +0.53 | +0.17 | 0 |
| | 2 mm cells | +1.37 | +0.25 | +0.08 |
| 230 MeV | one block | +0.69 | +0.18 | 0 |
| | 2 mm cells | +1.42 | +0.25 | +0.02 |

The first column less the second is the length of the steps: 0.08, 0.21, 0.35 and 0.51 mm in one block, 0.38, 0.88, 1.11 and 1.18 in cells. The second less the third is no. 29.

What is left between block and cells, 0.05(2) mm at 150 and 0.08(2) at 200 MeV, is not the range but its spread. 200,000 protons of 200 MeV without secondaries and nuclear reactions, constructor and command, where they end, mm:

| | mean way | its spread | mean depth |
|---|--:|--:|--:|
| one block, 31 steps | 260.750(7) | **2.953** | 260.491(7) |
| cells of 2 mm, 151 steps | 260.751(6) | 2.716 | 260.472(6) |
| one block, no step over 2 mm, 142 steps | 260.755(6) | 2.722 | 260.475(6) |

They go equally far. In long steps the energy straggles more: 9% more spread, without multiple scattering too (2.950 and 2.713), and the same spread when the fluctuations are off as well (1.233). A wider peak falls to 80% elsewhere: in the beams
the difference is 0.16 mm at 90% and 0.08 at 80%, and without fluctuations -0.03(2) at 80%. So a peak in one block is a little too wide or the one in cells too narrow. It is another dependence on the step, of the fluctuation
model, and stays as it is. Open: which width is right. The spread with ever shorter steps, or Bohr's variance summed along the way, would tell.

*Known?* In kind. Slides of a CERN summer student on Geant4 9.0 (M. Vladymyrov, "GEANT4 energy loss of protons, electrons and magnetic monopole", indico.cern.ch/event/10311) show waves in a proton's dose when
`linLossLimit` is low, cured by more points, and give the peak of 100 MeV 0.5 mm of accuracy. Grevillot et al. (NIM B 268, 2010, Geant4 9.2) saw the range move with the cut and the step. The release notes of 11.4 and
11.5 and the History of the package name no repair. A report of the size in cells at today's settings was not found in a few searches, which proves nothing.

*What a repair would be.* (a) E(R) as the exact inverse of the spline R(E). (b) With the exact inverse nearly every step can take E - E(R - s), a loss of 1e-6 of the energy or more; s * dE/dx stays for the shorter ones, because in
vacuum and in thin gases R - s is R in double precision (docs/RISK.md V84). Then the step length does not matter any more: 0.000 mm between steps of 2, 0.2 and 0.02 mm when two Newton steps on R(E) give the inverse.
What remains is the same for all steps, 0.02 mm at 230 MeV from the quadrature that makes the range table, and 0.07 mm from the 7 points of dE/dx itself. A table made once does as well if it is fine enough, each point the
exact inverse: 203 points per decade are within 0.001 mm of Newton's, 105 within 0.013, 49 only within 0.27 at steps of 0.02 mm. A step then costs what it costs now, one look-up of the energy from a longer table, and
more steps make it; that is an estimate, not measured. Straggling is laid around the mean loss as before; only that mean moves, by up to 41 keV a step. Protons and ions, and by the same code muons and other hadrons, stop less deep; electrons do not move. For ions the 0.02 has to go too.

The port had the same tables and rule. Since V1245 (docs/RISK.md) it has by default what Geant4 has with 50 points, a limit of 5e-4 and 50 points for the delta rays; `G4GPU_STEP_RANGE=11.1.1` brings Geant4's back.

## 28. A phantom with cells below 1.41 mm holds tracks on its walls

`G4PhantomParameterisation::GetReplicaNo`, G4PhantomParameterisation.cc:278 (11.1.1), :276 (11.4.2, 10.7.3), :252 (11.5.0). Known: a user named the cause and the cure in the Geant4 forum in 2020
(geant4-forum.web.cern.ch/t/2275, 10.6). The answers there were that the test is right, and in 2022 that 11.0 should have solved it. It has not.

`fx - nx < kCarTolerance*fVoxelHalfX` asks whether a point is on a wall. `fx - nx` is a number of cells and the other side a length times a length. On a wall the left side is kCarTolerance / (2 h), so the
test holds only for 2 h h > 1 mm2: cells above 1.414 mm. In finer ones a track in the negative direction is put into the cell it has just left and makes steps of length 0, until the navigator pushes it on
after ten.

`small_cells` (`ref/findings/small_cells.cc`), e- of 20 MeV on a cube of water of 60 mm, `SetSkipEqualMaterials(false)`, 100 events:

| cells | 11.1.1: steps an event, of length 0, "track stuck" | 11.5.0 |
|---|--:|--:|
| 1.42 mm | 168, 0, 0 | 165, 0, 0 |
| 1.41 mm | 374, 183, 2,038 | 392, 201, 2,238 |
| 1 mm | 512, 273, 3,038 | 590, 312, 3,470 |
| 1 mm, the test with a length on both sides | 220, 0, 0 | not run |

3 of 30 runs of 100 events at 1 mm in 11.1.1 did not come to an end, nor did the one of 0.5 mm in 11.5.0: no step ends any more. Where they turn was not followed; with the corrected test 3,000 events ran
through. The energy in the water is the same, 12.496 +- 0.044 against 12.548 +- 0.043 MeV an electron. With the default, equal cells skipped, one material shows nothing, and blocks of water and bone 139 steps for
133, without a warning (the default has no. 26 instead).

The cure is `(fx - nx) * 2 * fVoxelHalfX < 2 * kCarTolerance`; `GetReplicaNo` is virtual, and the program has it as a derived class. The port has a grid of its own.

## 29. Too few delta rays just above their threshold

`G4VEnergyLossProcess::BuildLambdaTable`, G4VEnergyLossProcess.cc:444 (11.1.1), with `G4EmTableUtil::BuildLambdaTable`. Known: not looked for.

The rate of the delta rays above the production cut is a table of 7 points per decade that begins with 0 at the threshold. Behind it the rate rises within a few percent of the energy, and a spline over steps of 39% does not
follow. In water with cuts of 0.7 mm (0.278 MeV) a proton's threshold is 118 MeV and the rate at 122 to 160 MeV is 9 to 50% too low. What a delta ray would have taken is missing nowhere else: dE/dx holds only the electrons
below the cut. So the proton loses too little and stops deeper, whatever its steps are.

`delta_rates` (`ref/findings/delta_rates.cc`), G4EmCalculator's table against the same model asked directly, on the whole way of a particle in water, 11.1.1; protons and mu- in 11.5.0 the same:

| | delta rays, table | model | not lost | deeper |
|---|--:|--:|--:|--:|
| proton 150 MeV | 0.495 | 0.641 (-23%) | 44 keV | 0.076 mm |
| proton 200 MeV | 3.196 | 3.436 (-7.0%) | 75 keV | 0.140 mm |
| proton 230 MeV | 5.442 | 5.717 (-4.8%) | 88 keV | 0.170 mm |
| alpha 220 MeV/u | 19.11 | 20.17 (-5.3%) | 339 keV | 0.164 mm |
| mu- 100 MeV | 9.447 | 9.478 (-0.3%) | 10 keV | 0.019 mm |

Beams show it: 0.08(2), 0.17(3) and 0.18(4) mm in one block at 150, 200 and 230 MeV, 0.07(1), 0.17(2) and 0.22(4) in 2 mm cells (the table of no. 27). At 100 MeV there are no delta rays and no shift.

*What a user can do.* `/process/em/binsPerDecade 50` before `/run/initialize`: 0.001 mm is left. With `StepRangePhysics` of no. 27 beside it; alone it leaves 0.2 to 0.4 mm of no. 27 in cells of 2 mm. No process has a setter for this table.

The port has 50 points for this table by default, with no. 27 and under the same switch (docs/RISK.md V1245).

## 30. A half sphere loses a third of what comes at its flat face

`G4Sphere::DistanceToIn(p, v)`, G4Sphere.cc:1176 (11.1.1), :1166 (11.5.0). Known to its authors: above the code stands a list of "Known failure cases", one of them "start/end theta is exactly pi/2". Nothing is said at run time.

`G4Sphere(name, 0, 30*mm, 0, 360*deg, 0, 90*deg)`: the face at 90 degrees is a cone whose tangent is 1.6e16. Its two roots fall together, and rounding decides whether there is one. Rays through the flat face from outside, 20,000 a point:
35% are missed, at every radius from 0.01 to 29.9 mm, in the upper and the lower half, with and without an inner radius. **For one direction and one distance it is all or nothing**, for the rounding depends on z alone: straight on from 50, 100 or 200 mm
every ray is lost, from 1, 10, 30, 70 or 500 mm none. In through the round side and out through the flat one nothing is lost. An edge off by 1e-6 rad is met always, by 1e-8 rad 14% are lost, by 1e-9 rad 35%.

The tracking does not catch it. Energy in a half ball of water, 30 mm, QBBC, as a share of the same program with `G4Ellipsoid(name, 30*mm, 30*mm, 30*mm, 0, 30*mm)`:

| beam on the flat face, from 50 mm | world | Geant4 11.1.1 | Geant4 11.5.0 |
|---|---|--:|--:|
| photons 6 MeV, straight on | vacuum | **0.0%** | **0.0%** |
| the same **from 70 mm** | air | 99.9 +- 4.9% | - |
| photons 6 MeV, directions up to 60 degrees | vacuum | 60.4 +- 2.3% | 62.3 +- 2.4% |
| the same | air | 66.2 +- 2.5% | 65.2 +- 2.5% |
| photons 6 MeV, straight on; up to 60 degrees | water | 86.1 +- 3.5%; 87.5 +- 3.4% | - |
| protons 100 MeV, straight on | vacuum | **0.0%** | **0.0%** |
| the same | air | 63.0 +- 1.4% | 62.4 +- 1.3% |
| protons 100 MeV, up to 60 degrees | vacuum | 64.7 +- 1.1% | 65.0 +- 1.2% |
| protons 150 MeV, straight on; up to 60 degrees | water | 71.8 +- 1.4%; 68.4 +- 1.7% | - |

One seed a row, 20,000 to 40,000 photons or 2,000 to 4,000 protons: a row of 0 or 100% needs no more, every ray of such a beam has the same z. In vacuum the beam from 50 mm gives nothing and the one from 70 mm everything (1,000 geantinos each).

*What a user can do.* `G4Ellipsoid` with equal axes, where no ray is missed (it has no inner radius), or 90 degrees less 1e-6 rad, which moves the face by 0.03 um at 30 mm.

The port meets every ray by default (docs/RISK.md V1274); `G4GPU_HALF_SPHERES=11.1.1` brings the fault back.
