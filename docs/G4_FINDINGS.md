# Faults found in Geant4 itself

What this port found in Geant4 while matching it. The port reproduces each one but number 25, because the standard is Geant4
as it is. One entry a fault: versions, class and line, what happens, size, how to see it with Geant4 alone.
The reproducers are `ref/findings/findings.cc`, built with CMake against any Geant4 install. "Run" means that
the program was run on that version; "read" that only its source was compared.

| # | class | versions | effect |
|---|---|---|---|
| 1 | `G4UnstableFragmentBreakUp` | 11.1.1 run, 11.4.2 same file, 11.5.0 run | momentum not conserved: 1.4 MeV/c in the example; in 11.5.0 12.5 MeV/c and 10 keV |
| 2 | `G4BinaryCascade` | 11.1.1 and 11.5.0 run, 11.4.2 read | 3 in 10,000 interactions of 800 MeV protons on C12 gain 230 MeV |
| 23 | `G4NistManager::ConstructNewIdealGasMaterial` | 11.1.1 and 11.5.0 run, 11.4.2 read | every gas made by it has 93.15% of its density |
| 25 | `G4Hype` | 11.1.1 run, 11.4.2 read; not in 11.5.0 (run) | a ray in the bore passes the wall: 2% of them with stereo angles of 5 and 20 degrees |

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
