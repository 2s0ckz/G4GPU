# Faults found in Geant4 itself

What this port found in Geant4 while matching it. The port reproduces each one, because the standard is Geant4
as it is. One entry a fault: versions, class and line, what happens, size, how to see it with Geant4 alone.
The reproducers are `ref/findings/findings.cc`, built with CMake against any Geant4 install. "Run" means that
the program was run on that version; "read" that only its source was compared.

| # | class | versions | effect |
|---|---|---|---|
| 1 | `G4UnstableFragmentBreakUp` | 11.1.1 run, 11.4.2 same file, 11.5.0 run | momentum not conserved: 1.4 MeV/c in the example; in 11.5.0 12.5 MeV/c and 10 keV |
| 2 | `G4BinaryCascade` | 11.1.1 and 11.5.0 run, 11.4.2 read | 3 in 10,000 interactions of 800 MeV protons on C12 gain 230 MeV |
| 23 | `G4NistManager::ConstructNewIdealGasMaterial` | 11.1.1 and 11.5.0 run, 11.4.2 read | every gas made by it has 93.15% of its density |
| 26 | `G4RegularNavigation`, `G4PhantomParameterisation` | 11.1.1 and 11.5.0 run, 11.4.2 read | electrons in a phantom of equal cells: 2% too much energy in it, 27% too little behind it |
| 28 | `G4PhantomParameterisation` | 11.1.1 and 11.5.0 run, 11.4.2 read | cells below 1.41 mm: tracks stand still ten steps at a wall, and some runs do not end |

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
