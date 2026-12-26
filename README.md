# G4GPU

A from-scratch CUDA port of Geant4, validated against a real Geant4 11.1.1 install.

The goal is not "a GPU Monte Carlo inspired by Geant4". It is Geant4's own answers, from
Geant4's own models, transcribed rather than re-derived — and checked against the library
itself rather than against textbook formulae or published tables. Where this port and Geant4
disagree, the disagreement is measured, written down, and given a reason.

It is a work in progress. The electromagnetic physics for photons, electrons, positrons,
protons and alphas is complete and agrees with Geant4 to machine precision in most places. The
hadronic and decay physics of Geant4's `QBBC` list is being ported in phases, to the plan in
[`docs/HADRONIC_PLAN.md`](docs/HADRONIC_PLAN.md): Phase 1 - every hadronic cross section QBBC
uses, the hadronic process framework and the elastic final states, decay, the complete
de-excitation chain, and transport for eleven more species - is on main, validated class by
class against the library. Phase 2 has landed single Coulomb scattering, PreCompound and the
closure of the negative-hadron question; decay, hadron elastic scattering, single Coulomb
scattering and the **neutron general
process** are wired into the transport, so a neutron interacts rather than streaming, its elastic
and capture final states act, and its B1 dose agrees with Geant4 to 0.01 σ with Geant4's general
process off and, since P22 carries that process's interaction count on the track in 11.1.1's
order, to 1.0 σ against QBBC as it ships (RISK V232). Phase 3 is on main
and, **since P15, is reached by a particle**: the Binary cascade with its whole collision tree,
the whole FTFP chain - the tuned parameters, the Glauber participants, the diffractive excitation
and the annihilation, the Lund string fragmentation, the string decay and the generator - the
whole Bertini cascade, and the at-rest captures. A proton, a neutron, a pion, a kaon, a deuteron,
a triton, a He3, an alpha and a real nuclide each draw an inelastic interaction length from the
cross sections, pick a model as `G4EnergyRangeManager` picks one, and get a final state; a
stopped μ⁻, π⁻, K⁻ or negative hyperon is captured rather than decayed. What is still refused is
named and counted with its rate. The strange and heavy species QBBC transports - the neutral kaons,
the hyperons and anti-hyperons, the charmed and bottom hadrons QBBC's FTF does produce - have their
data on main since P23b: cross sections, decay tables and the two cascades' acceptance of them, 65
species measured against the running QBBC (RISK V226-V229), and since P23a the sixteen strange
species are tracks: the charged eight through the hadron stepper, the neutral eight through a
stepper of their own, decaying in flight and at rest as `G4Decay` does and interacting through
P23b's cross sections (RISK V240-V244); since P23c the antiproton draws its hadronic lengths from
`G4ComponentAntiNuclNuclearXS`, scatters through `G4AntiNuclElastic` and annihilates through
FTFP, and the anti-neutron and the four light anti-nuclei are tracks too (RISK V250-V255). Still
refused by name: the charm and bottom hadrons, which have no `ParticleType`.
The largest hole P15 had - `G4BinaryLightIonReaction::Interact`,
every ion at or above 50 MeV per nucleon, which is where a therapeutic alpha beam lives - is closed
by P9e's cascade since the second pass, and the hydrogen target (`Propagate1H1`) since P18, which
took the 1 GeV proton beam from +14% to -0.6% of Geant4, and the destroyed-nucleus branch
(`FillVoidNucleusProducts`) since P20, which was every refusal the cascade still made inside
`Interact` and took the 4 GeV alpha beam from +12.1% to -3.8% of Geant4 at a tenth of the sweep's
counts; what parted the alpha rows at the full counts was Geant4's neutron bookkeeping (RISK V219),
which P22 reproduces: the 4 GeV alpha reads -0.46% (1.0 σ) at the full counts since. The photon's,
 electron's and muon's nuclear
interactions are wired since P19 - the photon's inside `G4GammaGeneralProcess` on Geant4's own
selection uniform, the leptons' as discrete processes - and the sweep's photon and electron beams
run with nothing inactivated on the Geant4 side; Geant4 itself never selects photo-nuclear at or
above 100 MeV inside that general process (RISK V207), and the port does the same. Since P21 the
photon's selection inside that process is Geant4's own in two more places - no Rayleigh term from
2 m_e up, and the photo-nuclear share read from Geant4's table 9 at its 51 nodes - and what the
general process still is not, its zone totals and EM fractions as tables 0.4-0.9% off the models,
is named (RISK V223-V225). The [status
tables](#physics) below say exactly what is there and what is not.

---

## Where it stands

| | Geant4 11.1.1 | G4GPU | |
|---|---|---|---|
| **Example B1**, 2M gammas of 6 MeV, dose in the scoring volume | 427.385 ± 0.87 pGy | 426.196 ± 0.87 pGy | **0.97 σ** |
| **Bragg peak**, 100 MeV protons in water, QBBC with inelastic scattering on both sides, R80 | 77.720 mm | 77.681 mm | **−0.039 mm** |
| plateau dose, 0–59.8 mm | — | −0.094% | per proton |
| distal 80–20 width | 1.169 mm | 1.186 mm | +0.017 mm |
| energy contained (the neutrons leave on both sides) | 97.6119% | 97.7312% | +0.12% |
| **Electron shower**, 100k e− of 1 GeV in 4 m of water, R80 | 1,079.26 mm | 1,081.70 mm | **+2.44 mm** |
| energy contained in the phantom | 97.6448% | 97.8498% | +0.21% |

**New in this version (2026-12-26, evening), in short.** Details are below or under the number in [docs/RISK.md](docs/RISK.md).

*Doses that change. Run a result again if it is one of these:*
- a source exactly on a face of a solid: the solid could get 1.3 to 2.6 times its dose (V1271)
- a very large run of heavy ions: no limit of rounds any more that ends it with too low a dose (V1033)
- electrons in and beside copies (`G4PVReplica`, `G4PVParameterised`): 1.3% in a row of thin discs (V1270)
- protons, muons, pions, kaons and ions: they end up to 1.4 mm less deep than in Geant4 as released, because its error with short steps is repaired by default (V1245)
- half spheres: all particles meet the flat face now. This too is a fault of Geant4 that is repaired by default (V1274)

*Runs that end with an error now, and did not before:*
- solids that Geant4 refuses, such as a box of no thickness or a tube with its inner radius outside (V1275)
- a run that gives up particles with more than a hundred-thousandth of the beam's energy (V1033)

*Speed:*
- hadron beams on nuclei of more than 64 nucleons run 1.0 to 1.6 times as fast on a card of 12 GB (V1025); cards of 5 to 8 GB gain too (V1028)
- a primary takes 64 ns on the processor instead of 109, one of carbon 38 instead of 133, measured beside other programs (V1246).
- a run of a hadron beam begins about 0.3 s earlier (V1026)
- slower: carbon on lead on a card of 6 GB, by 12% (V1028); photons of 6 and 30 MeV in lead, by about 10% against the version of 2026-12-24, cause not known

*Compiling:* the engine has one more unit, which needs 7 GB of memory. A build that finds less than 8 GB free leaves it out and says so (V1031).

**Doses were wrong in some geometries in every version before that of 2026-12-25** (RISK V1207). Run a result of an earlier version again if its
geometry has one of these:

- *a G4Tubs, G4Cons, G4Sphere, G4Torus or G4Polycone with a phi cut-out* (a segment, not the full circle). Of rays through such solids of
  400 mm radius, 3 to 4% were never let out again and went on in the solid's material; at 50 mm radius 0.4%.
- *a daughter, other than a box or a voxel phantom, with a face on a face of its mother*, such as a rod in a pipe of the same length, slices that fill a
  tube, or an imported mesh that touches the box around it. A track that came in through that face crossed the mother's material. Wrong pieces of
  the path: 16% in a sliced tube, 2.6% for a rod in a pipe, 17% for a mesh that fills its box, 1.1% for a mesh with one face on the box's.

In any other curved or slanted solid about 2 rays in 100,000 were lost. Now 0 are lost and 0 pieces are wrong in 98 set-ups of 200,000 rays each: every solid alone, three
deep in itself, with faces on each kind of face, phantoms and meshes (`test_ray_exits`). Never concerned: boxes, voxel phantoms (also when they fill their mother), an
imported mesh that does not touch its mother's faces, and example B1.

**How wrong a dose could be**, in two set-ups made to send the whole beam through such a face (difference in the dose from Geant4 11.1.1; the slices are water and
acrylic glass in turn, wedge and box are water):

| beam | | ten slices of 20 mm that fill a tube of air | wedge of 30 degrees, 400 mm radius, and a box behind its phi face |
|---|---|---|---|
| photons 6 MeV | before | first slice −99%, second −38%, the others +3 to +5% | wedge +32%, box −6% |
| | **now** | all ten within 1.5% and 2.0 standard errors (first +1.5 ± 0.7%, second +0.9 ± 0.5%) | wedge +0.31 ± 0.24%, box −0.35 ± 0.32% |
| protons 150 MeV | before | first slice −99.8%, the next six −6 to −26%, Bragg peak one slice too deep | wedge +45%, box −99.6% |
| | **now** | the eight up to the Bragg peak within 0.23% and 1.8 standard errors (first −0.20 ± 0.14%); the peak in the right slice, the two behind it, 0.1% of its dose, within 1.4 standard errors | wedge −0.01 ± 0.05%, box +0.10 ± 0.15% |

**The Bragg-peak rows changed with P15 and are like for like again.** They used to compare two
transports with no inelastic process at all; with P15 and P9e both sides run QBBC's inelastic
scattering - the Binary cascade, Bertini, FTFP and the light-ion reaction - and a 100 MeV proton
makes neutrons that leave the phantom, so containment is compared side against side rather than
each against 100% (`tools/compare_depth.ps1`). Before P15: R80 77.730 against 77.742, plateau
+0.158%, width +0.014 mm. docs/PORTED.md 2.1.15 has every column between.

The B1 figure is **one sample**. Ten runs with different seeds (`/random/setSeeds 1 0` to `10 0`,
2,000,000 photons each) give 427.52 ± 0.28 pGy per 10,000 events; Geant4 11.1.1 gives 427.39 ± 0.87,
a difference of 0.14 σ. The ten doses scatter by 0.88 pGy, and each run prints an error of 0.87, so
the printed error is the real one (RISK V1122). The gate is 3 σ.

**Runs with different seeds are independent since the version of 2026-12-24**: seeds 1 to 101 share none of
183,046 showers told apart. Both numbers of `/random/setSeeds` count, and each must fit 32 bits. Up to
commit f7a4888 this was not so: seeds that differ only in their low bits ran the same showers in
another order, and the second number was ignored. A single run and its error bar were not affected;
an average over such seeds was, because its error bar came out too small (RISK V363, V1122).

**A very large run of heavy ions could print a dose that is far too low**, in every version before this one (repaired here, RISK V1033). A run whose particles were still flying 20,000 rounds after the last
primary was started ended there, and its dose lacked what they still carried. The case we know, 200,000 iron nuclei of 10 GeV per nucleon in the aluminium of example B1, gave 135.0 pGy a primary with a
printed error of 0.2%; Geant4 11.1.1 gives 300.0 ± 0.9%. In a comparison of 111 beams with Geant4, protons to iron, no other run gave up a particle. Of these 111 beams 110 agreed within 3 sigma at the first try, and the one outside, O16 of 10 GeV per nucleon in bone, agrees on new seeds (+0.10 ± 0.25%, RISK V1096). The version of 2026-12-26 gives 297.9 pGy (-0.7 ± 0.9%) for this beam because
fewer nuclei are in flight at once, but its limit is still there. **Now there is no such limit.** A long run says from time to time how far it is and goes on. The same 200,000 nuclei, all in flight at once as in the
old version, give 298.1 pGy ± 0.2% after 42,395 rounds, and no particle is given up. The 0.1% between that and the 297.9 is the repair of the range (V1245):
with `G4GPU_STEP_RANGE=11.1.1` this version gives the dose of the version of 2026-12-26 to the last printed digit (compared with 2,000 nuclei). A smaller iron run needed 35,393 rounds in a small pool and gave the same dose as in 7,528 rounds in a large one. Only particles that get nowhere are given up: up to eight are named with their energy, and if all of them together could
still give more than a hundred-thousandth of the beam's energy, the run ends with exit code 3 and prints no dose, unless the program calls `AllowDroppedTracks(true)`.

**The dose in Gy of voxel phantoms and of volumes with daughters was wrong in every version before that of 2026-12-26** (repaired there, RISK V1217). The deposited energy was
right, but it was divided by a wrong mass:

- *a voxel phantom with several materials:* by the mass it would have if all of it were the volume's own material. The dose was wrong by the mean density of the cells over the density of
  that material: **several hundred times too large if that was left as air**, which is what an imported phantom starts with.
- *a volume with daughters near its corners:* the daughters were counted in. A box of water of 20 cm with a 4 cm box of lead in each corner had 8 kg instead of 7.488, so the dose was 6.4% too small.

It concerned `G4PSDoseDeposit`, the builder and its generated projects, and the viewer: compile your project again. Energies in MeV, the `.dose` files (MeV per cell) and phantoms whose cells
all have the volume's own material were right, and example B1 has not changed in any digit.

**Electrons were wrong in and beside most solids in every version before that of 2026-12-26** (repaired there, RISK V1263). Run a result again if its beam is electrons or positrons, or a narrow beam of other charged particles, and its
geometry has a solid other than `G4Box`, `G4Trd`, `G4Orb` and a full `G4Cons` without a hole. The engine took the nearest surface to be closer than it is, often at distance 0, and then left out part or all of the sideways
displacement of multiple scattering. A `G4Polycone`, `G4Polyhedra`, `G4Trap`, `G4Tet`, boolean or voxel phantom also spoiled the volume it stood in and volumes of the same mother placed before it, boxes too and however far away.
Now every solid has Geant4's own distance, and 33,100 recorded steps of electrons, positrons, muons, hadrons and ions in and beside 26 kinds of solids and in a phantom are compared one by one in every full test; until
2026-12-25 all such recordings were made in boxes, which is why this was not seen. What was wrong before:

The size in dose, 20 MeV electrons on the axis of a water solid, against Geant4 11.1.1 (energy left in the solid, and in 50 mm of water behind it; errors 0.1 to 0.5% inside, up to 1% behind):

| solid | inside | behind |
|---|--:|--:|
| box | 0.0% | +0.3% |
| `G4Orb`, radius 50 mm | 0.0% | +0.4% |
| cylinder, radius 100 mm, length 20 mm | 0.0% | 0.0% |
| cylinder, radius 50 mm, length 100 mm | +0.2% | -3.4% |
| cylinder, radius 20 mm, length 100 mm | **+7.1%** | -3.1% |
| thin rod, radius 5 mm, length 100 mm | **+22%** | **-11%** |
| tube, radius 10 to 50 mm | +2.6% | -15% |
| hollow sphere, radius 20 to 50 mm | +1.9% | -6.9% |
| the 50 mm cylinder as `G4Polycone` | +1.4% | -28% |
| the box as a voxel grid, one total for the whole grid, cells of 2 and 5 mm | +2.0%, +1.6% | -27%, -23% |
| the same grid scored cell by cell (`G4PSEnergyDeposit3D`), 2 and 5 mm | **+0.1%, +0.1%** | not measured |
| a box with a small `G4Polycone` standing 200 mm beside it | **+2.3%** | **-29%** |
| plate with 1 hole, with 4 holes, booleans | +2.8%, +3.0% | not measured |

Torus, `G4Para`, ellipsoid and three quarters of a cylinder: +0.2 to +1.5% inside. **A voxel phantom scored cell by cell is nearly right**, because every step ends at the border of a cell: none of ten slices of 10 mm was more than 0.5% off,
in water, with 6 and 20 MeV electrons. Phantoms of several materials have not been measured. All rows of grids are against Geant4 with `SetSkipEqualMaterials(false)`.

Photons of 6 MeV: +0.3 to +0.7% (+-0.1%) inside the tube and -0.5 to -0.8% (+-0.14%) in the water behind it, where the first millimetre was 4.8% low; the plate with 4 holes read 1.0 +- 0.3% high; inside a polycone and the
voxel grid no difference was seen within 0.3%. Box and `G4Orb` agreed within 0.1 to 0.2%, inside and behind. A narrow beam spread too
little in a cylinder: muons of 100 MeV 6.5%, protons of 150 MeV about 2% after 100 mm of water. Neutrons, and protons' total energy, showed no difference.

**Every cell of a phantom ends a step now, except for photons** (RISK V1244), also when only one total is scored for the whole grid or nothing is. That is Geant4 with `SetSkipEqualMaterials(false)`. Geant4's default for a
`G4PhantomParameterisation` passes over cells of the same material in one step, and in 11.1.1 and 11.5.0 that makes the dose of electrons wrong: 2% too much inside and a third too little behind a phantom of 2 mm cells (20 MeV).

**The mass of some solids, and so the dose in Gy in them, was wrong in every version before that of 2026-12-26** (repaired there, RISK V1268). Energies in MeV were right, and an old dose can be put right by hand: times the
mass that was used, divided by the right one. The volume was estimated with random points in a cube, and part of the solid lay outside it or got too few points:

| scoring volume | the dose was |
|---|--:|
| `G4Polyhedra` with 3 sides, flat (radius 50, half length 10 mm) | **17% too high** |
| `G4Polyhedra` with 4 sides, flat | 2 to 4% too high |
| `G4Trap`, `G4Para` in our examples | 1.7% off |
| plate of 300 x 300 x 1 mm with a hole, made of a box | 1.2% off |
| `G4Tet` | 0.5% off |
| `G4Polyhedra` with 5 sides or more, or longer than wide; `G4Polycone`; `G4Hype` | about 0.1% or less |

Thin or small solids can be worse than these examples. Never concerned: `G4Box`, `G4Trd`, `G4Tubs`, `G4Cons`, `G4Sphere`, `G4Orb`, `G4Torus`, `G4Ellipsoid`, `G4Paraboloid`, imported meshes and the cells of a grid. Now the volumes of plain solids
are exact, and those of booleans are sampled in the box round them, to about 0.05% where the solid fills half of that box and less precisely where it fills little of it.

**A tapered `G4Trd` as the second solid of a `G4UnionSolid`, `G4SubtractionSolid` or `G4IntersectionSolid` was invisible to particles that reached it through its -x or -y side**, from 2026-09-05 until that of 2026-12-26 (repaired there, RISK V1269).
A beam from +x met it as it should, the same beam from -x passed as if it were not there; over random directions a third of the rays missed it. A tapered hole in a plate was filled for them, a tapered piece joined to a body was missing. Run such
a result again. A `G4Trd` by itself, as the first solid, or with two ends of the same size was right, and so were all other solids.

**Nuclei heavier than the heaviest element of the geometry had no known levels in the versions before that of 2026-12-26** (repaired there, RISK V1277). A reaction can leave such a nucleus: a proton on lead can leave bismuth. Its last energy then went into a smooth spectrum of photons instead of its known lines.
Geant4 reads a missing nucleus from its data when it first needs it. Now all of them are loaded at the start, in the same time as before for water and with 9 MB more memory on the card. Photons made by one nuclear reaction, before against now, with the same random numbers:

| beam | lead: photons | lead: their energy | iron: photons | iron: their energy |
|---|--:|--:|--:|--:|
| p 150 MeV | +43% | +5.9% | +11% | 0.0% |
| p 1 GeV | +5.5% | +0.6% | +2.1% | 0.0% |
| alpha 150 MeV/n | +8.6% | +1.1% | +3.1% | 0.0% |
| C12 300 MeV/n | +4.0% | +0.5% | +1.9% | -0.2% |

Most of the photons too many were below 50 keV. The dose of a beam should hardly change (estimated, not measured: less than 0.05% of the energy of 150 MeV protons in lead). A K- captured in lead gave 25.5 products instead of 24.7. The levels up to calcium were always loaded, so protons and alphas
in materials up to argon were not affected; tungsten should be like lead and titanium like iron.

**A `G4Polycone` or `G4Polyhedra` whose z planes are listed from above (z falling) was not there for the particles in every version before that of 2026-12-26**, and nothing said so (repaired there, RISK V1272). Geant4 takes the list in either order. Run a
result again if your geometry has one. Planes that go up and down again, which Geant4 takes in some cases, are refused by name now.

**Four more descriptions that Geant4 puts right without a word made a wrong solid here** (repaired in the version of 2026-12-26, RISK V1273). They were found by the same 176 constructor calls in Geant4 11.1.1 and in the port, 20,000 rays each; all others that Geant4 takes agree:

- a `G4Sphere` whose start plus delta theta is more than 180 degrees: "from 90 over 180 degrees", often written for half a ball, was not there at all, and "from 1 rad over 180 degrees" lacked 30%;
- a `G4Polycone` with a delta phi of 0 or less, which is the full circle in Geant4, was not there;
- a `G4EllipticalCone` with its cut above its tip had a second cone on top;
- a `G4Torus` over more than 360 degrees had a mass too large by the ratio, and so a dose in Gy too small.

**Wrong in every version before this one, and right now:**

*A source exactly on a face of a solid* (contamination on a wall, a flat source laid on a phantom, a cathode; RISK V1271). A particle that began on the face could go the wrong way at first: through the hole of a hollow solid as if it were
wall, or on in the solid's material behind its last face. Of an isotropic source on the face this was 32 to 33% of the particles on a full `G4Cons`, 14% on the inner wall of a full `G4Tubs`, 11% on an imported mesh, 3% on a box with a
hole, and 0.6 to 4.6% on a hollow or cut `G4Tubs`, `G4Cons`, `G4Sphere`, `G4Torus`, `G4Polycone` and on `G4Polyhedra`. Now the direction decides, as in Geant4, and 1 of 840,000 is off, by 0.0025 mm. **Run a result again if its particles
begin on a face of such a solid.** A source that is not on a face was right, and so were `G4Box`, `G4Trd`, a full `G4Tubs` from outside, `G4Orb`, `G4Para`, `G4Ellipsoid` and `G4EllipticalTube`.

The size in dose: isotropic sources exactly on the face of a solid of compact bone in water, MeV in the solid for each primary, with statistical errors:

| source | Geant4 11.1.1 | before | | now | |
|---|--:|--:|--:|--:|--:|
| side of B1's full cone, electrons of 3 MeV | 1.2497 ± 0.0010 | 2.1447 ± 0.0009 | **+72%** | 1.2518 ± 0.0010 | +0.17 ± 0.11% |
| the same, photons of 1 MeV | 0.08170 ± 0.00009 | 0.20948 ± 0.00015 | **+156%** | 0.08175 ± 0.00010 | +0.06 ± 0.16% |
| inner wall of a tube, 5 mm thick, photons of 1 MeV | 0.04122 ± 0.00007 | 0.05552 ± 0.00008 | **+34.7 ± 0.3%** | 0.04130 ± 0.00007 | +0.2 ± 0.2% |
| the same, electrons of 3 MeV | 2.1320 ± 0.0008 | 2.1338 ± 0.0008 | +0.08 ± 0.05% | 2.1328 ± 0.0008 | +0.04 ± 0.05% |

*Tracks that crept along a face* (RISK V1030, V1032). A particle scattered at a face and leaving almost along it could advance by a ten-millionth of a millimetre a step. After 20,000 steps it was given up, and the run gave only the number of
such tracks. It was about one in a million of the tracks scattered at a face of a `G4Trd`, and some in a billion on other solids. They leave in a few steps now. No dose is in doubt for it: the case that was found, one photon in 500,000 neutrons on lead,
had at most a ten-millionth of the dose. On an imported mesh about 2 in a billion still creep. If a track gets nowhere, it is ended, and the run prints its kind, energy and place; above a hundred-thousandth of the beam's energy in all, it stops without a dose (RISK V1033).

*Copies* (`G4PVReplica`, and `G4PVParameterised` that is not a voxel phantom; RISK V1270). The distance to the nearest copy, which limits the sideways displacement of electrons, was not Geant4's. In a row of eight thin discs with electrons of 3 MeV
the difference is 1.3% of the dose in the discs: that is Geant4 against itself, with its own distance and with ours of before. The steps are Geant4's now, and the dose is: 1.0121 ± 0.0002 MeV for each electron against Geant4's 1.0124 ± 0.0007. It was 1.0251 before.

*Descriptions of solids that Geant4 refuses* were built without a word, and the part was empty or had another shape: a box with a half length of 0 or less, a `G4Tubs` with an inner radius over its outer one, a `G4Sphere` over 0 degrees, a `G4Tet` with its
corners in one plane. The run ends now with the name of the solid, as in Geant4 (RISK V1275). Of 60,000 random descriptions of 15 kinds of solids, a third of the numbers odd, Geant4 and the port refuse the same 23,204; one more is refused here
only, a `G4Sphere` that begins at exactly 180 degrees of theta, in which there is nothing.

**Known faults of this version:**

- *`GetLastRunStats()` of a second run* has the nuclear reactions of all runs so far in `interactions` and `interaction_chunks`, and the largest of them in `max_queued_per_launch`. Its other numbers are the last run's alone. Take the difference until
  the next version, which repairs it (RISK V1298).
- *Thick shields:* no particle flies farther than 22.9 mean free paths between two interactions, because a random number here has 32 bits; Geant4 has no such limit. The part of a beam that passes a shield without an interaction is off by up to
  0.1% at 16 mean free paths, 0.8% at 18 and 6% at 20. It matters where splitting or weights make so small a part visible. Without them the statistics hide it below some 100 billion photons. For photons, a shield built of several slabs
  is right, because they draw a new length behind each face; for neutrons that does not help. Calculated, not measured; a later version repairs it (RISK V1300).
- *Layers thinner than a micrometre:* behind each face a charged particle goes 1e-7 mm without losing energy, so the loss in a layer of 100 nm is 0.1% too small, of 10 nm 1%, of 1 nm 10%. Read in the code, not measured (RISK V1301).
- *Volumes that overlap*, which is an error in the geometry in Geant4 too, do not limit each other's multiple scattering any more. The overlap check of the builder names them.

**Chains of boolean solids, and some G4Polyhedra, were wrong in every version before that of 2026-12-26.** What is beyond the limits is refused by name before the run now (RISK V1260 to V1262). Run a result
again if its geometry has one of these:
- *Boolean solids nested deep:* `G4SubtractionSolid`, `G4UnionSolid` and `G4IntersectionSolid` built from each other, for example a plate with holes subtracted one after the other. From 2 in a chain on with neutrons, from 3 on with photons and electrons, the run ended with
  "an illegal memory access"; the memory for it is reserved now, and 4 in a chain run. From 5 on the solid was not there for the particles, which showed as a wrong dose only if `G4GPU_STACK_BYTES` had been raised: a
  plate with 5 holes got no dose at all from 6 MeV photons. Place the holes as daughter volumes of the plate, or unite them in pairs, the pairs in pairs, and subtract that one union: 8 holes need 4 levels.
- *`G4Polyhedra`:* with 13 to 16 sides 1 to 4% of the paths were wrong, with 17 or more the solid was not there at all, and over a part of the circle it had another shape than in Geant4. 3 to 12 sides over the full circle
  were right and are what this version takes.

These two faults concern no other solid. Both limits will go in a later version.

**Seeds given in the program's code did not work before the version of 2026-12-25** (RISK V1208). `G4Random::setTheSeed(n)` before the run manager was
made was lost: every job gave the same run, whatever its seed. After it, the seed reached only the beam's random numbers and not the showers, so the jobs were not
independent and the error bar of their mean was too small. Seeds given with `/random/setSeeds` or `G4RunManager::SetRandomSeed` were right.

**Narrow beams were too narrow in every version before that of 2026-12-25** (protons, antiprotons, pions,
kaons and muons, RISK V1066): the sideways shift of a multiple-scattering step was left out. The
spread was up to 37% too small at shallow depth and 3 to 4% near the end of the range, and the dose
on the axis (within 1 mm) of a narrow 150 MeV proton beam was 2 to 3% too high from 4 to 16 cm. Dose
averaged over broad fields and depth-dose curves did not change (0.001 to 0.007% in four rows). The
sideways spread in water, nuclear interactions off on both sides, as a difference from Geant4 11.1.1:

| beam | depth | Geant4, rms | before | now |
|---|--:|--:|--:|--:|
| p 70 MeV | 16.4 mm | 0.153 mm | −16.8 ± 1.1% | +0.2 ± 0.7% |
| | 24.6 mm | 0.329 mm | −8.7 ± 0.5% | +0.1 ± 0.4% |
| | 32.8 mm | 0.561 mm | −5.2 ± 0.4% | +0.3 ± 0.3% |
| | 39.8 mm | 0.803 mm | −3.7 ± 0.2% | +0.1 ± 0.1% |
| p 150 MeV | 31.8 mm | 0.154 mm | −36.6 ± 2.0% | +1.9 ± 2.5% |
| | 63.6 mm | 0.582 mm | −11.4 ± 0.9% | +0.4 ± 1.0% |
| | 95.3 mm | 1.232 mm | −6.4 ± 0.6% | +0.2 ± 0.7% |
| | 127.1 mm | 2.092 mm | −4.1 ± 0.4% | +0.3 ± 0.5% |
| | 154.1 mm | 3.015 mm | −2.7 ± 0.3% | +0.5 ± 0.3% |

The dose of a narrow beam of electrons beside its axis, in the cells of a voxel phantom, was compared with Geant4 11.1.1 for the first time in this version (RISK V1303): 10 MeV in water in two sizes of cells, in lung, and along a wall between lung and soft tissue. Of 505 strips in depth one is above
3 sigma and none above 4; summed over the depth every strip agrees within 0.45%, with errors of 0.06% to 0.37%.

**Five faults of Geant4 11.1.1 are repaired here by default, and only these.** Each can be switched
back, every run they concern prints which form it used, and the gate compares with 11.1.1 through the switches.

- *The range table of μ⁻, π⁻, K⁻ and the antiproton* (Geant4's problem 2531, repaired in 11.1.2).
  `G4GPU_LOSS_TABLES=11.1.1` brings the released table back (RISK V1057).

  μ⁻ of 100 MeV in example B1, scoring volume of compact bone, dose per million primaries; the errors are statistics:

  | | µGy |
  |---|--:|
  | Geant4 11.1.1, as released | 2.0779 ± 0.0006 |
  | G4GPU with `G4GPU_LOSS_TABLES=11.1.1` | 2.0793 ± 0.0004 |
  | Geant4 11.5.0, as released | 2.3734 ± 0.0014 |
  | G4GPU as delivered | 2.3756 ± 0.0010 |

  The muon stops in the trapezoid, so its dose hangs on the range: 11.1.1 as released is 12.4% below 11.5.0 here, and G4GPU
  as delivered agrees with 11.5.0 (+0.09 ± 0.07%).

- *The depth of protons and ions depends on the length of their steps*, in all versions of Geant4 to 11.5.0. A proton goes deeper in a voxel phantom
  than in one block of the same water, and in the block deeper than its stopping power says. Muons, pions, kaons, alphas and heavier ions have
  it too; electrons do not. A second, smaller part comes from too few delta rays. Both are repaired here for all of them;
  `G4GPU_STEP_RANGE=11.1.1` brings Geant4's back (RISK V1245; nos. 27 and 29 of [docs/G4_FINDINGS.md](docs/G4_FINDINGS.md)).

  Protons in water, Geant4 11.1.1, depth where the dose has fallen to 80% behind the peak, mm deeper than in one block with both parts cured (errors 0.01 to 0.05):

  | | | as released | with the class below | and the command |
  |---|---|--:|--:|--:|
  | 100 MeV | one block | 0.08 | 0.00 | 0 |
  | | cells of 2 mm | 0.39 | 0.01 | 0.01 |
  | 150 MeV | one block | 0.29 | 0.08 | 0 |
  | | cells of 2 mm | 0.99 | 0.12 | 0.05 |
  | 200 MeV | one block | 0.53 | 0.17 | 0 |
  | | cells of 2 mm | 1.37 | 0.25 | 0.08 |
  | 230 MeV | one block | 0.69 | 0.18 | 0 |
  | | cells of 2 mm | 1.42 | 0.25 | 0.02 |

  **What you see: compared with Geant4 as released, protons here stop earlier by about the first column.** To have the same in your own Geant4, copy
  [ref/findings/step_range_physics.hh](ref/findings/step_range_physics.hh) and write

  ```cpp
  physicsList->RegisterPhysics(new StepRangePhysics);  // last, before SetUserInitialization(physicsList)
  ```

  and `/process/em/binsPerDecade 50` before `/run/initialize`. The command also refines Geant4's other tables, which stay here as they are.
  The 0.05 and 0.08 mm that stay in cells are no difference in range: in long steps the energy straggles more and the peak is 9% wider at its end, here as in Geant4.
  How this was checked: 69,000 single steps against Geant4 with the same finer tables, 0 differ. Single particles of 16 beams, in steps of any length down to 0.005 mm, against the integral of their stopping power in water, bone and lead: 0.03 mm off at most.
  In the worst of six materials 0.056 mm of water at 250 MeV per nucleon, 1.6e-4 of the range; the aim had been 0.02, and Geant4 as released is 1.9 mm off there. Nuclei: C12 0.05 mm, Fe56 0.14, Pb208 0.3, as in Geant4, whose
  charge of a nucleus stands still during a step.
  One thin layer, as in an ionisation chamber or a silicon strip, gets its mean loss to 0.004%, and to 0.35% at the worst single energy (antiprotons of 2.1 MeV in air; Geant4 as released 10%).
  On the card: 100,000 protons of 150 MeV into slabs of water, nuclear reactions off, two seeds. With the repair the dose ends at the same depth in slabs of 1 and of 2 mm, to 0.01 mm; with `G4GPU_STEP_RANGE=11.1.1` it ends
  0.70 mm deeper in slabs of 1 mm and 0.99 mm deeper in slabs of 2 mm (errors 0.01). The dose has fallen to 80% at 158.41 mm; the integral of the stopping power, which is the length of the path, gives 158.48.
  Protons of 150 MeV end in slabs of 0.5, 1 and 2 mm of water where they do in Geant4 11.1.1 with the same repair, within 0.006 mm (80% depth: +0.004 ± 0.006, -0.001 ± 0.004, +0.003 ± 0.003 mm).

- *Half spheres*, a `G4Sphere` with a theta edge at exactly 90 degrees, in all versions of Geant4 to 11.5.0 and here until this version. A third of the particles that come to the flat face from outside do not see it and pass as if the
  solid were not there. Which ones hangs on the last digit of a number, so a parallel beam can miss the solid as a whole: in Geant4 a half ball of water in vacuum got 0% of its dose from a parallel beam 50 mm above it, and 60 to 65%
  from mixed directions. Here every particle meets the face now: a million rays agree with the same half ball made as a `G4Ellipsoid`, which has no such fault, to 2.4e-11 mm.
  `G4GPU_HALF_SPHERES=11.1.1` brings Geant4's arithmetic back; it then loses as many particles as Geant4, but not the same ones (RISK V1274, no. 30 of [docs/G4_FINDINGS.md](docs/G4_FINDINGS.md)). **What you see: in such a solid the port gives more
  dose than Geant4.** To get the right dose from Geant4 itself, use a `G4Ellipsoid` with three equal axes and a cut at z = 0, or, with an inner radius, an edge at 90 degrees minus 1e-6 radian.

- *Neutrons below 1 keV* were captured at the rate they have at 1 keV, 200 times too rarely at thermal energy.
- *Neutrons behind a boundary*: the step up to it was charged with the next material's mean free path, so too many
  reacted there: 224.9 instead of 133.5 nGy in example B1 at 100 MeV. A block alone, with no other material in front
  of it, does not show it.

`G4GPU_NEUTRONS=11.1.1` brings both neutron faults back (RISK V219, V977). They sit in `G4NeutronGeneralProcess`, which
QBBC of 11.1.1 uses. The repaired neutron was tested against 11.1.1 with its three separate neutron processes, which have
neither fault: in B1, thermal, 1 eV and 1 keV neutrons together agree to −0.1 ± 0.8%, 14 MeV to −0.2 ± 0.5%, 100 MeV to
+0.4 ± 0.7% and 1 GeV to −1.5 ± 1.5%. Twenty rows with better statistics (100 MeV to 10 GeV in B1's trapezoid of bone, air,
aluminium, polyethylene and lead, 1 and 3 MeV at its face) all agree within 2 σ, in the mean by +0.11 ± 0.06%. The repair changes
Geant4's own dose in such a trapezoid by −33 to −57% for fast neutrons, in polyethylene by +1 to +7%. It reaches proton beams through their secondary neutrons:
1 GeV protons give B1's bone trapezoid 0.6 ± 0.1% less dose than in 11.1.1 as released, in Geant4 itself with its three separate neutron processes and in G4GPU alike. In G4GPU all of it comes from the boundary fault
(−0.8 ± 0.1%); the capture fault alone changes nothing that can be seen (0.0 ± 0.1%). G4GPU as delivered agrees with the separate processes to +0.1 ± 0.1%.

**What stays wrong for slow neutrons, as in Geant4 itself.** Their reactions with B10, Li6, He3 and N14 are too
rare at thermal energy, by a factor of 6 in 11.1.1 and 200 in 11.5.0, and 11.1.1 gives photons instead of the alpha, proton or
triton of B10, N14 and He3. **Do not use G4GPU, or QBBC, for boron neutron capture therapy, for He3, Li6 or BF3 counters, or for
borated shields.** In soft tissue about a tenth of a thermal beam's dose is missing.

The neutron data of 11.1.1 (G4PARTICLEXS4.0) also give slow neutrons a reaction of 0.1 to 3 barn that does not exist, with 6 to 8 MeV
of photons, in 27 elements: Se Br Rb Nb Ru Rh Sb Te Xe La Ce Pr Nd Sm Eu Tb Dy Ho Er Tm Lu Hf Re Os Ir Hg Th. In 20 cm of liquid xenon a
100 keV neutron leaves 2.03 MeV instead of 0.65 MeV (Geant4 11.5.0). Xenon detectors and LaBr3, CeBr3, LYSO and CdTe
crystals are concerned; tissue, water, air, concrete, steel, lead and tungsten are not. Between 10 eV and 1 keV the class's table is too
coarse for the resonances of heavy elements: reaction rates are 14 to 17% too high in the mean in iodine, 5 to 6% in uranium, 2 to 4% in tungsten.

**Fast neutrons.** Above 20 MeV the general neutron process of 11.1.1 reads its cross sections from ten points a decade. At 100 MeV that
is 1.4% too much in water and bone, and the dose behind 10 cm of them comes out 1.7 ± 0.2% higher than with Geant4's separate processes. G4GPU
copies this; with a finer table it agrees with them to −0.2 ± 0.2%.

**`G4_GRAPHITE` at low energy** (repaired in the version of 2026-12-25, RISK V1213): before it, protons, alphas and ions below 2 MeV per nucleon had a stopping power up to 8% too
low there (−8.1% at 0.1 MeV, −1.5% at 1 MeV), because the measured values for graphite were not used. It concerned the last 40 µm of a proton's range. The other 308
NIST materials were right.

**Programs that gave a wrong number in commit f7a4888 and before.** The B1 example, and runs with one gun particle, one energy
scorer a volume and materials from `G4NistManager`, are not concerned. Concerned is a program with one of these (RISK V1130 to V1135):

- *Gun:* an energy spectrum from a file (every primary had 0 MeV and the dose was zero); several particles an event by
  `G4ParticleGun(n)` or `/gun/number` (one was shot); a vertex with its own time; several primaries in one event (right mean,
  wrong uncertainty). `/gun/energy` and `/gun/position` without a unit now mean GeV and cm, as in Geant4; they meant MeV and mm.
- *Scorers:* `G4PSTrackLength`, `G4PSCellFlux` and `G4PSNofStep`, in the builder "len", "flux" and "count", showed the energy
  deposit in MeV; they are refused now. With several scorers on one volume, all but the last read zero. `G4PSDoseDeposit`
  returned MeV and returns Gy now. A project that an older builder wrote divides by the mass once more: save it again; the run says so.
- *Materials made by hand:* `G4Material(name, z, a, density)` and compounds with more than 90% of one element had no
  Sternheimer numbers (lead: 2.7% too much collision loss at 10 MeV); an element's own molar mass was ignored (heavy water got
  twice its deuterium); `AddMaterial` of a compound given by numbers of atoms took these for masses (water in lead got nine times
  its hydrogen); a gas's temperature and pressure were dropped. `atmosphere`, `bar` and `pascal` were 6.24e9 times too small,
  `year` had 365.25 days instead of 365, and `GetMass` left the daughters out.
- *Seeds:* in a program that calls `setTheEngine` (B1 and the builder's projects do not, unless the line in B1 was uncommented) the seed
  did not reach that engine, so all jobs shot the same primaries, with different histories; the uncertainty of their sum is too small.
- *Antinuclei:* after a reaction of an antideuteron, antitriton, anti-He3 or antialpha, every later ion above 3 GeV per nucleon handled by the same
  slot started from antinucleons. It needs both in one run; protons, pions and antiprotons are not affected (RISK V968).

Nothing announced these. Now each call works as in Geant4 or ends the program with code 2 and a sentence that names it and what to
use instead, so a program that ran before may stop now. [`docs/SURFACE.md`](docs/SURFACE.md) lists every call.

**Nuclear reactions, compared call by call.** The Binary cascade, Bertini, FTFP, the de-excitation, captures at rest and the photo- and
leptonuclear models were run beside a running Geant4 11.1.1 on the same random numbers, thousands of whole reactions each, and give the same
products; what is left are ties that the last digit of a number decides (RISK V957 to V970). On the way these were found and repaired. In commit
f7a4888 and before:

- *heavy ions on heavy targets, 1 to 6 GeV per nucleon:* a reaction with more than 168 products was refused and its products were lost; the run
  counted them at its end. That is 18% of the reactions of Fe56 on iron, iodine, tungsten and lead, 2% of O16's and 0.7% of C12's. Up to 512 fit now (V962);
- *light ions above about 4 GeV per nucleon:* one reaction in nine made another nucleon resonance of nearly the same mass than Geant4 (V960);
- *rare:* a kaon made inside a nucleus stood still, in 2 of 8,000 reactions of the Binary cascade (V957), and a fast rho, omega or K* never scattered on a nucleon (V961).

**Very fast hadrons radiate now.** Pions, kaons, protons and antiprotons have Geant4's bremsstrahlung and pair production since the version of 2026-12-25 (RISK V1072); all versions before
it left both out. A result of such a version is concerned if its particles come near these energies. The table gives the energy in GeV from which the two processes are 0.1%, 1% and 10%
of the particle's own energy loss (Geant4's numbers). In water and bone a pion of 10 GeV loses 0.2 to 0.3% by them, in lead 2.5%. Ions and hyperons have neither process in QBBC, and muons had both before.

| material | pions | kaons | protons, antiprotons |
|---|--:|--:|--:|
| water | 6.0, 33, 250 | 27, 140, 1060 | 53, 280, 2080 |
| polyethylene | 7.4, 42, 320 | 33, 180, 1350 | 65, 350, 2650 |
| air | 6.1, 35, 270 | 28, 150, 1140 | 55, 300, 2240 |
| compact bone | 4.9, 27, 200 | 23, 120, 840 | 45, 230, 1660 |
| aluminium | 3.7, 20, 140 | 18, 87, 610 | 35, 170, 1200 |
| iron | 2.3, 12, 79 | 11, 52, 340 | 22, 100, 670 |
| copper | 2.1, 11, 72 | 10, 48, 310 | 21, 94, 620 |
| tungsten | 1.2, 5.5, 34 | 6.1, 25, 150 | 12, 48, 290 |
| lead | 1.1, 5.2, 32 | 5.9, 23, 140 | 12, 46, 270 |

The B1 and Bragg-peak rows of the table at the top are from the full test run of the version of 2026-12-26 (one run each); the
electron shower was taken by P14d — WentzelVI
dispatched for e± above 100 MeV and the continuous loss in `G4VEnergyLossProcess::AlongStepDoIt`'s
shape (RISK V95, V96). The B1 row is the one that moved: −0.071 ± 0.0045 pGy on the mean of
five seeds, 0.0166% of the dose, which the loss restructuring accounts for to the sign and the
order. The proton rows did not move at all; the electron shower row is the curve
[`RISK V96`](docs/RISK.md) records in full.

A twelve-beam sweep of the same geometry from September, electromagnetic physics only - photons, electrons, protons, alphas - is in [`docs/B1_SWEEP.md`](docs/B1_SWEEP.md), with the
sweep of 700 rows that has replaced it (below, "Throughput"). What it found is closed: electrons above 100 MeV lost up to 54% of their dose (RISK V64); the 1 GeV beam is at
+0.02 ± 0.04% now (V1069, open question 5).

The alpha rows moved with P20. At a tenth of the sweep's counts the 4 GeV alpha reads **-3.82%**
(2.6 sigma) where it read +12.10% (3.7 sigma), the port's rms down from 2.73% of its dose to
Geant4's own 1.06%, and the 840 MeV alpha -1.68% (2.0 sigma). At the full counts both rows sit low,
by 1.1% and 2.6%, and with the five ion inelastic processes held off on both sides they agree to
0.1%: the residual was Geant4's neutron bookkeeping (open question 7, closed by P22). With the
neutron's interaction count carried in 11.1.1's order the 4 GeV alpha reads -0.46% (1.0 σ), the
deuteron -0.08%, the He3 +0.25%, and the two neutron beams +0.64% and -0.90% against QBBC as it
ships, where they read -41% and -37%. The 840 MeV alpha stayed at -0.85% (3.2 σ), in the
ion-inelastic chain (RISK V232). In the sweep of 700 rows the ten alpha beams from 100 MeV to 10 GeV per nucleon in water and bone all agree within 1.3 σ.

**Doses in this trapezoid, port against Geant4 11.1.1**, with the faults of 11.1.1 switched back on in the port (`G4GPU_LOSS_TABLES=11.1.1`, `G4GPU_NEUTRONS=11.1.1`) and new seeds on both sides. K- and
antiprotons of 100 MeV in water agree with Geant4 11.1.1 within 1 sigma, -0.04 ± 0.20% and -0.03 ± 0.23%, measured with the version of 2026-12-26. The other rows were measured with the version of
2026-12-24 (RISK V1042, V1069, V1073); six beams of its were run again with this one, and all six agree with it within 2 sigma (photons of 6 and 30 MeV in lead, mu- of 100 MeV in bone, pi-, K- and antiprotons of 100 MeV in water).
The dose of both in depth, where they stop and before and behind it, agrees too: no region of a 300 mm block is off by more than 0.3%, with errors of 0.1 to 0.4% (V1248).

| beam | material | port against Geant4 |
|---|---|--:|
| photons 1 GeV | water, bone | +0.08 ± 0.07%, +0.02 ± 0.06% |
| photons 10 GeV | water, bone | +0.08 ± 0.07%, -0.04 ± 0.07% |
| e- 1 GeV | water | +0.02 ± 0.04% |
| mu- 100 MeV | bone | +0.06 ± 0.04% |
| mu- 300 MeV | lead | -0.03 ± 0.03% |
| pi+ 300 MeV | bone | -0.18 ± 0.11% |
| K- 100 MeV | water | -0.04 ± 0.20% |
| antiproton 100 MeV | water | -0.03 ± 0.23% |
| deuteron 100 MeV/n, gun at the face | water, bone | +0.06 ± 0.06%, +0.08 ± 0.06% |
| triton 100 MeV/n | water, bone | +0.15 ± 0.13%, +0.13 ± 0.13% |
| triton 100 MeV/n, gun at the face | water | -0.01 ± 0.07% |
| C12 300 MeV/n | water | -0.24 ± 0.16% |

### Throughput

**In short.** One Titan V against one i9-10850K, example B1, event loop on both sides, version f7a4888 (the rates of the version of 2026-12-26 are in a table below): every one of the 214 beams that were also run on one core is faster on the card, 2.1 times at least. Against
Geant4 11.1.1 with ten threads, one a core, photons, electrons and muons are faster in every row (3.9 to 18 times in the table below), protons up to 1 GeV in water and bone 1.8 to 6 times. **Many hadron and ion beams are slower than those ten threads:** 298 of 700 rows,
most of all in lead (47 of 70 rows, 0.27 times at the worst), at 1 GeV per nucleon and above, and stopping pi-, K-, antiprotons and antineutrons, which came to 0.4 to 0.5 times.

**This version against that of 2026-12-24**, on a quiet machine (2026-12-26, two runs of each beam, 4% apart at most). Both had Geant4 11.1.1's range table for protons and ions, this version by the switches `G4GPU_STEP_RANGE`, `G4GPU_LOSS_TABLES` and `G4GPU_NEUTRONS`,
because the older one has no other. **They are as fast as before**, within that scatter. This version as it ships, with its repairs on, was not timed; for all other beams the latest rates are those of the version of 2026-12-26 below.

| beam in B1 | events a run | version of 2026-12-24, events per second | this version, 11.1.1's tables | |
|---|--:|--:|--:|--:|
| p 1 GeV, bone | 800,000 | 44,200 | 44,800 | +1.4% |
| C12 300 MeV/n, water | 200,000 | 10,080 | 10,260 | +1.8% |
| Fe56 300 MeV/n, water | 100,000 | 3,870 | 3,880 | +0.4% |

What volumes beside the beam cost: ten blocks of bone in the beam, the others a quarter of a metre beside it in the same box of water, which has no other division. 1,000,000 particles, two runs that agree within 1.2%:

| event loop | 10 volumes in the box | 30 | 100 | 300 |
|---|--:|--:|--:|--:|
| photons 1 MeV | 0.33 s | 1.08 times as long | 1.44 times | 2.6 times |
| p 150 MeV | 5.8 s | 1.03 times | 1.10 times | 1.27 times |

A voxel phantom, a `G4VoxelGrid`, does not search among its cells one by one.

**The version of 2026-12-26, timed the same way** (2026-12-26, two runs of each beam that differ by 1.2% at most, one run of Fe56 at 1 GeV/n; Titan V at 1335 MHz and 38 to 53 °C, never throttled; as it ships, all repairs on).
The run sizes are those at which the older version was fastest; pi- and K- were slower with twice as many events there, so other sizes give other rates. Geant4's rates are ten threads on the i9-10850K: for lead from the same hour, for
the others from the sweep below (November). Events per second:

| beam in B1 | events a run | version f7a4888, its best rate | version of 2026-12-26 | Geant4 11.1.1, ten threads | card against ten threads |
|---|--:|--:|--:|--:|--:|
| photons 6 MeV, B1 as it ships | 32,000,000 | | 2,750,000 | | |
| photons 6 MeV, lead | 32,000,000 | | 2,220,000 | 178,000 | 12.5 |
| photons 30 MeV, lead | 16,000,000 | | 788,000 | 87,400 | 9.0 |
| photons 1 GeV, bone | 8,000,000 | 464,500 | 451,600 | 57,200 | 7.9 |
| e- 1 GeV, bone | 1,000,000 | 171,100 | 162,900 | 27,400 | 5.9 |
| mu- 1 GeV, bone | 4,000,000 | 299,400 | **799,500** | 76,800 | 10.4 |
| p 100 MeV, water | 3,200,000 | 373,900 | 432,700 | 110,300 | 3.9 |
| p 1 GeV, bone | 800,000 | 56,600 | 43,400: slower than before | 31,000 | 1.4 |
| n 1 GeV, bone | 800,000 | 27,600 | 48,900 | 34,500 | 1.4 |
| pi- 100 MeV, water | 800,000 | 7,440 | 17,100 | 14,700 | 1.17 |
| pi+ 1 GeV, bone | 800,000 | 24,300 | 35,900 | 27,900 | 1.29 |
| K- 100 MeV, water | 400,000 | 3,880 | 6,900 | 8,700 | **0.79** |
| K+ 1 GeV, bone | 800,000 | 34,600 | 42,000 | 38,400 | 1.09 |
| antiproton 100 MeV, water | 400,000 | 5,560 | 11,300 | 10,600 | 1.06 |
| antiproton 1 GeV, bone | 800,000 | 9,130 | 10,900 | 19,400 | **0.56** |
| deuteron 1 GeV/n, bone | 400,000 | 13,000 | 14,600 | 18,400 | **0.80** |
| alpha 100 MeV/n, water | 800,000 | 79,700 | 68,900: slower than before | 54,200 | 1.27 |
| alpha 1 GeV/n, bone | 400,000 | 9,410 | 8,750: slower than before | 10,200 | **0.85** |
| C12 300 MeV/n, water | 200,000 | 11,500 | 9,990: slower than before | 6,340 | 1.58 |
| C12 1 GeV/n, bone | 100,000 | 2,440 | 2,890 | 2,920 | 0.99 |
| Fe56 300 MeV/n, water | 100,000 | 4,530 | 3,780: slower than before | 2,200 | 1.72 |
| Fe56 1 GeV/n, bone | 50,000 | 539 | 548 | 330 | 1.66 |

- **Slower than ten threads of Geant4** in this table: antiprotons, deuterons and alphas of 1 GeV per nucleon, and K- that stop. Hadrons and ions in lead were not timed again; take them as slower where the sweep says so.
- *Slower than f7a4888:* p of 1 GeV by 23%, Fe56 and C12 of 300 MeV/n by 17 and 13%, alpha of 100 MeV/n by 14% and of 1 GeV/n by 7%, e- and photons of 1 GeV by 5 and 3%. The two versions were not timed on the same day. For p of 1 GeV and alpha of 1 GeV/n it is the limit on the
  tracks in flight, below; for the others the causes are not separated yet.
- **One setting is worth trying for long runs of protons, kaons, pions, deuterons, antiprotons and alphas of about 1 GeV per nucleon:** with the environment variable `G4GPU_IN_FLIGHT=0`, which starts all primaries at once, they ran 6 to 36% faster
  with the same printed doses (protons in bone up to 58,700 events/s instead of 43,000, alphas 10,250 instead of 8,750). Do not set it for protons, pions or antiprotons of 100 MeV or for muons, which lose 6 to 41%. Nor for large runs of heavy ions
  at high energy: the dose stays right in this version, but 200,000 Fe56 of 10 GeV per nucleon ran at 113 events/s with it and at 205 without. A coming version is to choose by itself.
- *Photons in lead against the version of 2026-12-24,* in turn on the same machine: 30 MeV take 11% longer (18.3 s and 18.3 s, now 20.3 s and 20.3 s), and 6 MeV about 10% (medians of four pairs of runs: 13.1 s before, 14.4 s in the version of 2026-12-26, or 2.44 and 2.22 million photons a second). The cause is not known.
- *Protons and neutrons, large runs* (one run each, beside compiles): the event loop of a million neutrons of 100 MeV in water took 5.6 s instead of 7.9, of a million protons of 150 MeV 4.2 s instead of 6.0 (RISK V1023).
- *pi+ of 20 and 30 MeV* are 1.8 and 2.2 times faster (V1008); *K+ of 3 MeV*, three million in water, take 3.8 s in the kernel of their reactions instead of 37 (V1183).
- *Electrons and positrons are slower than in the versions before:* a step takes 19 to 23% longer. About half of it is most likely the call of the function that gives the distance to the nearest surface, which a coming version tries to avoid; the other half came with the new layout of the tracks and is not explained yet. A step of a photon costs what it did, but photon beams make electrons. These numbers are times of single kernels at a fixed clock.

Speeds are those of the whole event loop, primaries and scores included ("event loop" in the output). The line "time" may not be compared between versions: up to the version of 2026-12-24 it began after all primaries of the run had been made, since then they are made inside it.

**Measured by the acceptance sweep, rerun whole on the tree of commit f7a4888 (P59, 2026-12-21/23, docs/RISK.md
V358-V362, docs/B1_SWEEP.md).** One Titan V against one i9-10850K, example B1 with the scoring
trapezoid's material set, QBBC as it ships on both sides. "port": events/s at the row's first saturated
count (the count doubled until the rate rose by no more than 3%). "per core": Geant4 serial, events /
User. "box": Geant4 on ten workers (the ten physical cores), events / Real, its start-up measured
inside the timer and under 5% of User. The Geant4 rows are P27's (2026-11-21/22). Every row is a line of
`docs/sweep/p27/rerun/runs.csv`.

**682 of the sweep's 700 compared rows agree with Geant4 inside 3 sigma**, at about 1% statistics a side or better:
44 species as primaries, 10 keV to 10 GeV (per nucleon for a nucleus), in water, bone, air, aluminium,
polyethylene and lead. By tier: 206 of 210 (100 MeV-10 GeV in water and bone), 189 of 189 (air, Al,
PE), 52 of 61 (lead), 44 of 46 (the rarer species at 1 GeV), 191 of 194 (the low end). Two rows have no
dose: a 10 GeV photon or electron in lead stops on the track pool's FATAL at the default settings; both run,
and agree, with 10,000 events in flight (V362). Of the 18 rows outside, eight are hadrons in lead, whose dose is
high on average by 0.79 +- 0.14% at 300 MeV and 1.90 +- 0.22% at 1 GeV (at 10 GeV +1.00 +- 0.45%, not
certain; up to +6.3%, kaon- at 1 GeV). The cause of the excess in lead was found and repaired in the version of 2026-12-24: the
excitation energy of long-lived nuclei was left as dose, and kaons and hyperons broke up the nucleus with the wrong model (V1081, V1082, V1087). All 20 hadron rows in
lead at 300 MeV and 1 GeV, run again with new seeds and those repairs, are inside 3 sigma; the kaon- at 1 GeV stands at +0.13 +- 0.21%. On average G4GPU
is still 0.16 +- 0.07% above Geant4 there, which may be chance or a small common cause; that is being looked at. Two more are the triton at 100 MeV/n
(-1.4 and -1.5%), one the 10 MeV neutron in bone (+1.1%), and seven lie between 3.0 and 3.8 sigma; V359 and
V360 name each. Of these the triton is repaired since 2026-12-24 (+0.15 ± 0.13% in water, +0.13 ± 0.13% in bone, V1042), the neutron too (+0.17 ± 0.13%), and so is the omega- of 1 GeV in bone (0.00 ± 0.07%, V1089). All rows of a side share one random seed, so they are not 700 independent tests: a
row's error is right, the error of a mean over rows is larger than it looks (V1091). This replaces P27's count (549 of 630, V340) and the separate counts of the four
packages that answered it (P43-P46, V342-V357).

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

The electron's 1 GeV rate is at 1,000,000 events: that version could not run more than ~1.6M of them at once (V336), this one can. The muon's rate is 0.62x what P27 measured (480,533):
that version integrated the pair-production cross section on every step above 850 MeV. Since the version of 2026-12-24 it is read from Geant4's table (V1041), and mu- of 1 GeV in bone make 799,500 events/s (table above), 1.7x what P27 measured. Geant4's box is 7.9x one core on Fe56 and only
1.6x one core on a 1 MeV photon, where its event dispatch costs as much as the event. "Gun at the
face" is tier 4's `/B1/gun/z 39.999 mm`, 1 um upstream of the trapezoid.

**Hadron beams on nuclei of more than 64 nucleons are faster in this version**, with the dose unchanged within its errors (RISK V1025). Time of the event loop in 30 cm of the material on the Titan V, the mean of two runs:

| beam | events | before | now | |
|---|--:|--:|--:|--:|
| p 1 GeV on lead | 20,000 | 34.6 s | 22.1 s | 1.57 times as fast |
| n 150 MeV on silver | 60,000 | 19.4 s | 13.7 s | 1.42 |
| p 200 MeV on lead | 60,000 | 5.6 s | 4.4 s | 1.27 |
| n 150 MeV on lead | 60,000 | 19.5 s | 15.8 s | 1.23 |
| pi- 100 MeV on lead | 40,000 | 22.1 s | 21.4 s | 1.03 |

On this card, with 12 GB, carbon, electrons and photons did not change, nor did anything in water, tissue or air. Cards of 6 to 8 GB gain too: 4,000 protons of 1 GeV on lead took 9.3 s with the memory
of a card of 8 GB and take 7.0 s now, one run each (RISK V1028; the Titan V was told to use no more than such a card has, a card of that size has not been tried). On 6 GB a carbon beam on lead is
12% slower than before (290 MeV per nucleon, 8.2 s for 7.3 s, one run each), because the memory for the new part comes from places that such beams use. The compile of this part needs about 7 GB of memory. **A build
that finds less than 8 GB free leaves it out and says so**, and the program says it again: the physics is the same, and such runs take 1.6 to 4 times as long (RISK V1031).

**The history, kept as measured.** The first three rows are of an RTX 3070 (double precision, best of three), the others name the Titan V; none is a rate of the version of 2026-12-26 or later. Events per second in real time, excluding initialisation - geometry, physics tables, data
loading - and excluding the final dose report. This is host wall clock over generating every
primary and running every batch, the same scope as Geant4's own `G4Timer`, which brackets
`InitializeEventLoop` to `TerminateEventLoop`.

| example B1, 6 MeV gammas, 2M events | events/s | 2M events |
|---|--:|--:|
| **real time, primaries generated host-side through `GeneratePrimaries()`** | **1.71 × 10⁶** | 1172 ms |
| reference driver, primaries generated on the device | 2.40 × 10⁶ | 832 ms |
| *GPU kernels alone, B1 (measures less - see below)* | *2.09 × 10⁶* | *959 ms* |
| Titan V, P32 (RISK V283-V285): example B1 2M 6 MeV gammas, GPU time, best of 3 | 3.83 × 10⁶ | 522 ms (516 before P32) |
| Titan V, P32: proton 1 GeV, 200,000 events, final stage | 12,624 (1,872 before) | 15.8 s (106.8 s) |
| Titan V, P32: pi+ 10 GeV, 100,000 events, final stage | 6,095 (1,577 before) | 16.4 s (63.4 s) |
| Titan V, P32: Fe56 56 GeV, 5,000 events, final stage | 9.10 (5.45 before) | 549.5 s (918.2 s) |
| Titan V, P33 (RISK V287-V292, the live list sorted by material and energy within a species): example B1 2M 6 MeV gammas, GPU time, best of 3 | 4.70 × 10⁶ | 425 ms (520 before P33) |
| Titan V, P33: proton 1 GeV, 200,000 events, final stage | 13,635 (12,964 before) | 14.7 s (15.4 s) |
| Titan V, P33: pi+ 10 GeV, 100,000 events, final stage | 6,627 (6,239 before) | 15.1 s (16.0 s) |
| Titan V, P33: Fe56 56 GeV, 5,000 events, final stage | 9.12 (9.10 before) | 548.4 s (549.2 s) |
| Titan V, P34 (RISK V293-V298: the interactions wait for a full-width drain, and each interaction launch strides its bucket): example B1 2M 6 MeV gammas, GPU time | 4.55 × 10⁶ | 440 ms (435 before P34) |
| Titan V, P34: proton 1 GeV, 200,000 events, final stage | 22,135 (13,669 before) | 9.0 s (14.6 s) |
| Titan V, P34: pi+ 10 GeV, 100,000 events, final stage | 9,513 (6,498 before) | 10.5 s (15.4 s) |
| Titan V, P34: Fe56 56 GeV, 5,000 events, final stage | 100.6 (9.12 before) | 49.7 s (548.5 s) |
| Titan V, P37 (RISK V303-V306: the species' stepping launches at once on their own streams, and the loop's read-backs through mapped memory): example B1 2M 6 MeV gammas, GPU time, best of 3 | 4.94 × 10⁶ | 405 ms (425 before P37) |
| Titan V, P37: proton 1 GeV, 200,000 events, final stage | 23,515 (22,309 before) | 8.5 s (9.0 s) |
| Titan V, P37: pi+ 10 GeV, 100,000 events, final stage | 10,246 (9,798 before) | 9.8 s (10.2 s) |
| Titan V, P37: Fe56 56 GeV, 5,000 events, final stage | 123.2 (100.6 before) | 40.6 s (49.7 s) |
| Titan V, P37: Fe56 56 GeV, 20,000 events, final stage | 130.1 (116.3 before) | 153.7 s (171.9 s) |
| Geant4 11.1.1, QBBC as it ships, one core (P37 V303): Fe56 56 GeV, 2,000 events serial; 500 events on 10 workers (out\lead\cpu_rates.md) | 40.3 a core-second; 31 a core-second | User 49.6 s; User 16.2 s |
| Titan V, P36 (RISK V307-V312: the Binary cascade and the light-ion reaction as data - stages over 16,384 and 2,048 lanes, the field transport one item per secondary; doses within 0.01 sigma of the thread path, the relaxed rule of V302): example B1 2M 6 MeV gammas, GPU time | 4.30 × 10⁶ | 465 ms (431 before P36: the pools' memory) |
| Titan V, P36: proton 1 GeV, 200,000 events, final stage | 25,390 (22,161 before) | 7.9 s (9.0 s) |
| Titan V, P36: pi+ 10 GeV, 100,000 events, final stage | 10,390 (9,824 before) | 9.6 s (10.2 s) |
| Titan V, P36: Fe56 56 GeV, 5,000 events, final stage | 165.5 (100.6 before) | 30.2 s (49.7 s) |
| Titan V, P36: Fe56 56 GeV, 20,000 events, final stage | 295.6 (116.9 before) | 67.7 s (171.1 s) |
| Titan V, P40 (RISK V313-V317: the flat Bertini and FTF designs refused by measurement - a Bertini drain is as long as its slowest cascade, an FTF interaction has two strings and 70% of its time in the de-excitation; the flat pools only in the final hadronic stage): example B1 2M 6 MeV gammas, GPU time | 4.90 × 10⁶ | 408 ms (433 before P40: the pools no longer built in stage 1)
| Titan V, P40: proton 10 GeV, 50,000 events, final stage (new row) | 8,085 | 6.18 s |
| Titan V, P39 (RISK V320-V324: the Binary cascade's nuclei from P38's nucleus factory, a request per set-up keyed on the cascade, the set-up every round, stragglers finished on their own lane; the light-ion reaction's factory measured and off by default, V322): example B1 2M 6 MeV gammas, GPU time, best of 3 | 4.64 × 10⁶ | 431 ms (433 before P39) |
| Titan V, P39: proton 1 GeV, 200,000 events, final stage | 41,895 (27,932 before) | 4.8 s (7.2 s) |
| Titan V, P39: pi+ 10 GeV, 100,000 events, final stage | 13,538 (11,412 before) | 7.4 s (8.8 s) |
| Titan V, P39: Fe56 56 GeV, 5,000 events, final stage | 227.5 (205.1 before; 234.3 with the light-ion factory on) | 22.0 s (24.4 s) |
| Titan V, P39: Fe56 56 GeV, 20,000 events, final stage | 353.9 (334.7 before; 390.6 with the light-ion factory on) | 56.5 s (59.8 s) |
| Titan V, P41 (RISK V325-V329: the de-excitation tail off the interaction slots - a 4,096-entry tail pool for the flat Binary cascade and a 1,024-entry one for the light-ion reaction, launched when full or idle; every dose and step count integ/p40's to the digit): proton 1 GeV, 200,000 events, final stage | 32,800 (28,268 before) | 6.10 s (7.08 s) |
| Titan V, P41: pi+ 10 GeV, 100,000 events, final stage | 11,921 (11,409 before) | 8.39 s (8.77 s) |
| Titan V, P41: proton 10 GeV, 50,000 events, final stage | 8,852 (8,101 before) | 5.65 s (6.17 s) |
| Titan V, P41: Fe56 56 GeV, 5,000 events, final stage | 223.3 (204.5 before) | 22.4 s (24.4 s) |
| Titan V, P41: Fe56 56 GeV, 20,000 events, final stage | 401.9 (335.8 before) | 49.8 s (59.6 s) |
| Titan V, P41: example B1 2M 6 MeV gammas, GPU time, best of 3 (no pool in stage 1) | 4.95 × 10⁶ | 404 ms (404 before) |
| Titan V, P42 (RISK V331-V334: the light-ion reaction's nuclei from the nucleus factory by default - a reaction that would outgrow its 256-track flat record is CONTINUED from its state on a record with the thread path's capacities, never rerun; 0 capacity hand-backs, the campaign inside 3.1 sigma): Fe56 56 GeV, 5,000 events, final stage, best of 3 | 258.8 (247.5 before, integ/p41) | 19.3 s (20.2 s) |
| Titan V, P42: Fe56 56 GeV, 20,000 events, final stage | 459.4 (415.4 before) | 43.5 s (48.1 s) |
| Titan V, P42: C12 12 GeV (ref/b1ion/C12_12000.mac), 50,000 events, final stage | 2,311 (2,169 before) | 21.6 s (23.0 s) |

At the time of those first three rows (September) the first was **10.4% slower** than the same program built at the commit before the step
hook and the pooled scheduler - 1.91 × 10⁶ - measured interleaved, five runs each way, with no
overlap between the two sets. Two changes bought that, and both are per-track bandwidth:

- The **`G4Track` state** - the accessors behind `GetParentID`, the three clocks,
  `GetTrackLength`, the vertex, `GetCreatorProcess`, `GetWeight`, `GetPolarization` and
  `GetTrackStatus` - is 136 of the 236 bytes a track slot costs, and measured **8.0%** on its
  own. It is on by default because a `GetParentID()` that does not work is a bigger defect than
  a slower run. [`docs/G4STEP.md`](docs/G4STEP.md) has that measurement and the way to get most
  of it back.
- The **species-agnostic pool** cost the remaining ~2.5% when it was measured: four more bytes on
  every track for its species, and the index lists that hand each kernel its own species
  contiguous at launch. Those lists were five arrays each sized at the whole pool; they are now
  one array bucketed by a counting sort, four bytes a slot for any number of species, at the cost
  of one extra launch per iteration.

The dose is bit-identical across three seeds with identical step counts through both, so this is
bandwidth and not physics. The reference driver, which keeps its own per-species buffers on
purpose, is where it was.

The gap between the first and third rows is **~105 ns per event** (103 to 110 across four runs),
flat from 1M to 2M events - which is the check that says the cost above is on the device and not
in the API:
the virtual call into your `GeneratePrimaries()`, two `G4UniformRand()` draws, `sample_primary`,
and the readback into the primary array. That is the price of the Geant4-shaped API, not of the
transport, and it is 18% of a B1 run only because a 6 MeV gamma is cheap - 13 track-steps per
event. On a heavier problem the same 105 ns is a smaller share.

It was 198 ns until `G4Event` stopped allocating. A `G4PrimaryVertex` owns a
`std::vector<G4PrimaryParticle>`, so a generator that built one on the stack and added it did
two mallocs and two frees per event for a single primary. `G4Event::NewPrimaryVertex` hands
back a reused slot whose particle vector is cleared but not freed; `AddPrimaryVertex` assigns
into a slot rather than pushing a new one. Nothing was removed from the API and the dose did
not move by a digit.

**The GPU-only number is not the one to compare against Geant4.** It is measured with CUDA
events from the first kernel, so it cannot see primary generation, and quoting it against
Geant4's `Real=` would be comparing a smaller thing to a larger one. `examples/B1` prints both,
labelled, for that reason. `src/host/transport_run.cuh` documents which is which.

The same seed gives the same particles and the same printed doses at any batch size (measured for photons and neutrons at three sizes of the pools; for protons of 200 MeV, before and after another beam, every one of 838,869 steps is the same in every bit, and the stored dose agrees to 15 digits, since the order in which deposits are added is not fixed, RISK V1296; for the other charged hadrons and ions it follows from the design). An
exception is a card with too little free memory for the pools that speed up nuclear cascades (the log says so): the cascades then use other random numbers, with the same physics. The last bits of a sum depend on the order in which the card adds.

`G4GPU_FP32` compiles the whole transport in single precision; every number in this file is of double precision.

**What costs the time in hadron beams.** A nuclear reaction on the card is launched for thousands of tracks at once and lasts as long as its slowest cascade. From September on, when the reactions were first wired, that made
every hadron beam five to eight times slower than one core of Geant4 (V193). The Binary cascade and the light-ion reaction have since been cut into stages (the "flat pools", V300 to V334), and none of the 214 beams that were run on one core too is slower than it. Captures at rest,
Bertini and FTFP still run whole, which is why stopping pi-, K- and antiprotons and beams of several GeV gain least.

---

## How it is validated

Two mechanisms, and the project's whole claim rests on them.

### The oracle

`ref/dump/g4dump.cc` links the real Geant4 11.1.1 library and dumps its models — cross
sections, stopping powers, correction terms, tables — to CSV at `%.17g`. Every physics test in
`tests/` reads those CSVs and compares. Nothing is checked against a paper or a remembered
formula; the reference is the library.

`tools/g4src.sh` refuses to run against a Geant4 whose version does not match the oracle's, so
a silent upgrade cannot quietly invalidate every number in the repository.

The CSVs themselves are **not** checked in — they are about 1 GB of Geant4's answers. What is
checked in is the dumper and `ref/oracle/run.bat`, which regenerates them.

### The dual build

`ref/proton/proton_depth.cc` and `examples/B1/` are each **one source file compiled twice**:
once against the real Geant4 install, once against this port's Geant4-shaped headers in
`src/g4`. The geometry, the beam, the binning, the scorers and the physics list are one
description rather than two that have to be kept in step, so the only thing that can differ
between the two runs is the transport.

### The pipeline

`build_all.bat` is what decides whether the PHYSICS is correct. It builds the transport engine,
the dose drivers and example B1; builds and runs 160 tests - every cross section, model, final
state, table, material, geometry and transport test; runs example B1 against a 2M-event Geant4
reference with a σ gate; runs the proton depth-dose comparison; checks batch-vs-macro
equivalence and mesh import, that every physics switch changes the answer and that the pool
size does not. Nothing lands on `main` without it green. Since RISK V221 it rebuilds only what
changed - nvcc's own dependency file per engine unit and per test - and compiles and runs the
tests six at a time: about half an hour when nothing changed, 3 h 40 min when every unit of the engine and half of
the tests were new, other compiles beside it (2026-12-26, one graphics card's code and the PTX). Since RISK V233 a change to a
hadronic model header rebuilds the units that carry the models and not the stepping units.

`build_extras.bat` is the rest, split off on 2026-10-02 (RISK V220): the viewer and the
model-builder GUI, 25 tests (render, UI, the builder's voxel scenes, the trajectory store, and runs of whole scenes: seeds, weights, scorers event by event, the electron dose in and
behind solids of every kind), the two custom-hook projects, whose own engines take most of its two hours when a kernel changed, example B1's vis macros, both selftests, and that a project
generated by the builder GUI compiles and agrees with the builder. A release has passed both.

`tools/quick.ps1` runs a named subset in ~15 seconds for iterating.

---

## Physics

Accuracies below are the **worst case over the whole comparison grid**, against Geant4's own
model output. `< 1e-6` means the test prints `0.0000%` — the deviation is below its print
resolution. Machine-precision figures are quoted as they are printed.

### Implemented and validated

#### Photons

| Geant4 model | what | test | worst deviation |
|---|---|---|---|
| `G4KleinNishinaCompton` | Compton cross section | `test_vs_oracle` | < 1e-6 |
| `G4KleinNishinaCompton::SampleSecondaries` | Compton final state | `test_vs_oracle` | < 1e-6 |
| `G4PairProductionRelModel` | pair production, cross section and final state, with LPM; above 30 GeV the cross section is Geant4's integral with the pair model's own LPM functions since P26 (RISK V246) | `test_vs_oracle`, `test_gamma_general_tables` | < 1e-6; 6e-16 at every node to 100 TeV |
| `G4LivermorePhotoElectricModel` | photoelectric, EPICS2017 data | `test_photoelectric` | < 1e-6 (21,022 points) |
| `G4SauterGavrilaAngularDistribution` | photoelectron direction | `test_photoelectric` | < 1e-6 |
| `G4LivermoreRayleighModel` | Rayleigh cross section, EPICS2017 | `test_rayleigh` | < 1e-6 (3,400 points) |
| `G4RayleighAngularGenerator` | Rayleigh deflection, Cullen three-term fit | `test_rayleigh_angular` | 2.9 sigma over 154 comparisons ² |

#### Electrons and positrons

| Geant4 model | what | test | worst deviation |
|---|---|---|---|
| `G4MollerBhabhaModel` | restricted and unrestricted dE/dx, delta-ray cross section | `test_vs_oracle` | < 1e-6 (966 pts) |
| `G4SeltzerBergerModel` | bremsstrahlung below 1 GeV, from the G4EMLOW tables | `test_brems` | < 1e-6 (726 pts) |
| `G4eBremsstrahlungRelModel` | bremsstrahlung above 1 GeV, with LPM | `test_brems_rel` | 0.108% (1,284 pts, 1 MeV–100 TeV) |
| `G4eeToTwoGammaModel` | positron annihilation, at rest and in flight | `test_annihilation` | < 1e-6 (1,764 pts) |
| `G4UrbanMscModel` | multiple scattering below 100 MeV, cross section | `test_urban_general`, `test_msc` | **6.7e-16** |
| `G4WentzelVIModel` | multiple scattering above 100 MeV, where Geant4 hands over from Urban; the transport mean free path table `G4VMscModel::xSectionTable` holds. **Live in transport since P14d**: `em::kWentzelLeptonMscWired` is `true`, and what held it `false` for a package was the one-unit `transport_run.cu` and not the physics (RISK V83, V95) | `test_electron_hi`, `test_lepton_transport` | **5.1e-16** at the table's 602 nodes; 0.20% between them; +448 B of kernel stack frame, and the gamma gate identical to the track-step |
| `G4LossTableBuilder` | the e+- dE/dx, range and inverse-range tables the transport reads - 100 eV to 100 TeV, 7 bins per decade, one per species | `test_electron_hi` | **3e-9** above 0.1 MeV (6,174 pts); exact at the nodes above 1 MeV; 0.0068% in the bottom decade |
| `G4EmModelManager` | the `1 + del/E` continuity factor across G4eBremsstrahlung's 1 GeV model boundary, which is why the tabulated cross section is not the model's | `test_electron_hi` | exactly 1 at and below 1 GeV; 2.0% at 1.06 GeV in water |
| `G4VEnergyLossProcess::AlongStepDoIt` | the lepton's continuous loss in Geant4's own shape — `length × dE/dx` first, the range inversion only above `linLossLimit` = 0.01 — and the energy balance on the device: deposited + secondaries + escaped + refused against the primary energy, per track | `test_lepton_transport` | **1.8e-15** over 2,048 tracks, 1 MeV to 10 GeV, e± ; a 20 MeV e− through 4 m of vacuum loses **4.1e-24** of its energy, against **1.0** before (RISK V96) |
| `G4UniversalFluctuation` | energy-loss fluctuations | `test_fluctuation` | mean preserved to < 0.1% |
| `G4VRangeToEnergyConverter` | production cuts | `test_cuts` | 0.018% |

#### Hadrons and ions

| Geant4 model | what | test | worst deviation |
|---|---|---|---|
| `G4BraggModel` | proton dE/dx below 2 MeV, PSTAR / ICRU / Ziegler branches | `test_bragg` | < 1e-6 |
| `G4BraggIonModel` | ion dE/dx below 2 MeV/u, ASTAR branch | `test_bragg` | 0.001% |
| `G4BetheBlochModel` | dE/dx and delta rays above the boundary | `test_hadron` | < 1e-6 |
| `G4ICRU73QOModel` | dE/dx for **negative** hadrons below the boundary | `test_icru73qo` | < 1e-6 (1,212 pts) |
| `G4MuBetheBlochModel` | muon dE/dx and delta rays (the transport's since P46) | `test_muon`, `test_mu_radiative` | < 1e-6; delta rays replayed deviate for deviate |
| `G4EmCorrections` | shell, Barkas, Bloch, Mott, high-order | `test_corrections` | 0.0003% |
| `G4ionEffectiveCharge` | effective charge and its correction | `test_ion_charge` | < 1e-6 |
| `G4ICRU49NuclearStoppingModel` | nuclear stopping | `test_nuclear_stopping` | 0.0017% |
| `G4IonFluctuations` | fluctuations for alpha, He3 and ions (Yang + Geissel) | `test_ion_fluctuation` | **6.3e-16** (2,058 pts) |
| `G4MuBremsstrahlungModel`, `G4MuPairProductionModel`, `G4ModifiedMephi` | muon radiative losses and, since P46, their final states and the pair sampling tables | `test_muon`, `test_mu_radiative` | < 1e-6; final states replayed deviate for deviate to 5e-15, tables bit for bit |
| `G4hBremsstrahlungModel`, `G4hPairProductionModel` | hadron radiative losses | `test_hadron_radiative` | < 1e-6 |
| `G4WentzelOKandVIxSection` | the Wentzel single-scattering engine | `test_wentzel` | 0.0002% (12,266 pts) |
| `G4UrbanMscModel`, ion branch | multiple scattering for alpha, He3, the deuteron, the triton and every real nuclide — the model QBBC actually gives them, `fMinimal` step limit, `facrange` 0.2, no lateral displacement. Validated, and **live in transport since P8e**: `kUrbanIonMscWired` is true, open question 2 | `test_ion_msc` | transport mfp **6.9e-16** (1,200 pts); step limit and both path conversions **exactly 0** (750 rows); angle within 3.4 σ and χ²/bin 2.18 over 300 cells × 400,000 draws |
| `G4WentzelVIModel` | multiple scattering for the muons and the singly charged hadrons | `test_wentzel_msc` | round trip < 1e-6; single-scattering sampler within 3.3 σ over 240 cells × 400,000 draws || `G4CoulombScattering` + `G4eCoulombScatteringModel` | single Coulomb scattering, the discrete partner of WentzelVI: e± above 100 MeV, every charged hadron from 100 eV | `test_coulomb_scattering` | cross section exact (0 to 5.5e-15) on 17,520 points at both cuts; sampler χ²/bin 2.87 over 4.8 M draws |
| `G4ScreeningMottCrossSection` | the Mott/Rutherford ratio | `test_mott` | see note ¹ |
| `G4ComponentBarNucleonNucleusXsc` | Barashenkov nucleon–nucleus cross sections, Z = 2…92 | `test_nucleon_xs` | **2.0e-15** (10,738 pts) |

² A rejection sampler has no closed form to diff, so this compares the first two moments of
cos(theta) over a million draws per point against a million of Geant4's. 2.9 standard errors
over 154 comparisons is sampling noise. It found a real bug on its first run - see RISK.md V9.

¹ The Mott table is interpolated; `test_mott` reports the interpolation residual against
Geant4's own tabulated points, which is 0.28–4.6% depending on energy — that is the table's
own coarseness, and the port reproduces Geant4's interpolated value exactly.

#### Hadronic physics, decay and de-excitation - Phase 1 of the QBBC port

Everything in this table is transcribed and checked against the library, and all of it is reached
by a particle.

| Geant4 | what | test | worst deviation |
|---|---|---|---|
| `G4HadronicProcess`, `G4EnergyRangeManager`, `G4CrossSectionDataStore` | PostStepDoIt/FillResult semantics, the random model choice across an overlap, element and isotope selection | `test_hadronic_process` | exact; selection frequencies within 0.002 of Geant4's over 200,000 draws |
| `G4HadronElastic`, `G4ChipsElasticModel` + the CHIPS p/n cross sections, `G4ElasticHadrNucleusHE`, `G4NuclNuclDiffuseElastic` | elastic final states | `test_elastic_models` | **bitwise** on sampled −t, cos θ, recoil; HE tables one ulp; distributions within 3.7 σ over 176 points × 20,000 |
| `G4PARTICLEXS` reader: `G4ParticleInelasticXS`, `G4NeutronInelastic/Elastic/CaptureXS`, `G4GammaNuclearXS` (< 130 MeV); `G4BGGNucleonElastic/InelasticXS` (all branches), `G4BGGPionElastic/InelasticXS`, `G4UPiNuclearCrossSection`, `G4ComponentGGHadronNucleusXsc`, `G4ComponentGGNuclNuclXsc`, `G4HadronNucleonXsc`, `G4NuclearRadii`, the `G4NeutronGeneralProcess` tables | every cross section QBBC's hadronic chain asks for | `test_hadronic_xs`, `test_particlexs` | 1,109,871 points at 1e-12; 29 of 33 buckets **bit-exact**, the rest one ulp |
| `G4ExcitationHandler` and its tree: `G4Evaporation` with the 68-channel GEM set, `G4FermiBreakUpVI`, `G4PhotonEvaporation`, `G4CompetitiveFission`, `G4UnstableFragmentBreakUp`; `G4NucleiProperties`, the pairing/shell corrections, `G4NuclearLevelData` | de-excitation of an excited fragment into fragments and gammas | `test_deex_*` (5 tests) | masses, corrections, probabilities exact; the whole PhotonEvaporation5.7 dataset (174,411 levels) bit for bit; `BreakItUp` within 4.1 σ over 2.5 M products |
| `G4PreCompoundModel`, `G4PreCompoundEmission`, the six `G4PreCompound*` fragments, `G4PreCompoundTransitions`, `G4GeneratorPrecompoundInterface` | pre-equilibrium emission and the cascade-to-de-excitation hand-over | `test_precompound` | 374,345 exact comparisons, worst 1.2e-14; `DeExcite` within 3.8 σ over 2.35 M products |
| `G4Decay`, `G4DecayTable`, `G4PhaseSpaceDecayChannel`, `G4MuonDecayChannel`, `G4KL3DecayChannel`, `G4DalitzDecayChannel`, `G4NeutronBetaDecayChannel` | decay for π±, π⁰, μ±, K± and the neutron | `test_decay` | every deterministic comparison exactly 0; spectra within 3.7 σ over 2,160 bins; **reached in transport** |
| `G4NeutronRadCapture`, `G4NeutronCaptureProcess` | neutron radiative capture, hydrogen and compound branches | `test_capture`, `test_neutron_general` | deterministic 0; capture gammas and residuals within 3.5 σ; **reached in transport**, 35,535 captures over four materials at 3.10 secondaries each and a longest cascade of 10 |
| `G4ParticleDefinition` rows for 30 species; the neutral step; neutrino accounting | species and transport plumbing | `test_species`, `test_neutron` | 376 comparisons exact |
| `G4NeutronGeneralProcess` in the transport: the combined table on the device, the sub-process by the partials, and the two configurations `had::HadronicStage` switches between | the neutron's one discrete process, and the separate `hadElastic`/`nCapture` pair that Geant4 builds with the flag off | `test_neutron_general` | 61,230 exact comparisons of the uploaded tables at every node and bin midpoint of both grids, worst 1.9e-16; sub-process frequencies against the partials over 40 cells × 200,000 draws, worst **2.57 σ** against a 5 σ gate; `step_neutral` host against device over 4,800 tracks, **0 disagreements**, and bit-identical at a different block size |

#### Phase 3 - the inelastic models

All of these are on main, and **since P15 every one of them is reached by a particle**
([`docs/PORTED.md`](docs/PORTED.md) 2.1.15). The models are not in the stepping kernels: a
stepper draws the interaction length, chooses the model as `G4EnergyRangeManager` chooses it,
and queues the track; five separate interaction kernels — one per model, because ptxas cannot
compile four of them into one module (RISK V189) — run it out of a pool of 1.6 MB workspace
slots. What each package did not finish is still refused by name inside it, and P15's own
validation measures how often the transport hits each refusal.

| Geant4 | what | test | worst deviation |
|---|---|---|---|
| `G4Fancy3DNucleus` with `G4NuclearFermiDensity`, `G4NuclearShellModelDensity` and `G4FermiMomentum`; the nuclear fields (`G4ProtonField`, `G4NeutronField`, the pion fields); `G4RKPropagation` with `G4KM_NucleonEqRhs`/`G4KM_OpticalEqRhs`; `G4KineticTrack`; `G4BinaryCascade::ApplyYourself`'s `theBCminP` branch and `G4BinaryLightIonReaction`'s fusion arm | the Binary cascade's foundations, shared with FTF, and the two arms that reach a compound nucleus without a cascade (P9) | `test_bic_nucleus`, `test_bic_apply`, `test_bic_imr` | densities 3.2e-16 over 360 points, Fermi momenta 3.8e-15 over 130, the fields 2.4e-14 over 750 with 750 barriers exact, all on replayed nuclei. P9b, P9c and P9d added the whole `im_r_matrix` collision tree under the cascade - the NN cross sections and angular distributions, `G4Clebsch`, `G4XResonance`, the 306 `G4Concrete*` channels and their six composites with the buffered cross sections, the resonance masses and widths with `SampleResonanceMass`, the meson-baryon elastic and to-resonance channels, the annihilation channel's widths, `G4Scatterer`'s time to interaction and `G4CollisionManager` - **bitwise over 391,331 comparisons** in `test_bic_imr`, with twelve RISK entries on what Geant4's own tables and classes do (V91-V94, V106-V113). P9d has added the pieces `Propagate` is made of - `FindCollisions`, `ApplyCollision`, `CaptureNucleons`, `DoTimeStep`, the Pauli block, the absorbers, the exit through `DeExcite` - and `G4KineticTrack::Decay` behind a contract header shared with FTFP (`bic/kinetic_decay.cuh`, 126 species and 638 decay channels), each exact against its oracle. **`Propagate` runs end to end for nucleons and pions**: replayed off a recorded random stream so the draw count is part of the comparison, 729 structural comparisons exact (impact-parameter tries, uniforms consumed, every product's code and creator, the fragment's A, Z and holes), momenta at 8.7e-14; the campaign of 1.96 million cascades over {p, n, π±} × {100, 400, 800, 1400 MeV} × {C, O, Al, Fe, Pb} passes with a worst yield at 3.89 σ where the expected maximum of 12,930 normals is 3.9; 0.027% of events refused, each by name. Four bookkeeping bugs the tape caught each looked like physics (RISK V162, V163). P9e then wrote `G4BinaryLightIonReaction::Interact`: all twenty taped ion reactions replay Geant4's own random stream exactly (every draw, every product, momenta at 1.4e-11), and the campaign of 800,000 ion reactions - {d, α, C12} × {50, 200, 1000} MeV/u × {C, O, Al, Fe}, plus Fe56 on Al27 and Fe56 at 200 and 1000 MeV/u - passes with species yields at 4.02 σ, 2,416 of its events refused by name; getting there found that Geant4's `G4RandGauss` is `RandGaussQ` and that MSVC evaluates a `G4ThreeVector(a, b, c)` right to left (RISK V180, V181). P18 then answered the hydrogen target: `Propagate1H1` transcribed, 320 taped events bitwise (6,534 structural comparisons exact, momenta at 9.6e-16), a 3.2-million-event campaign inside its bands, and Geant4's habit of answering a proton on hydrogen below 500 MeV with its 200th elastic scatter asserted rather than excused (RISK V204). **Refused by name**: `FillVoidNucleusProducts`, 0.3% of ion events and 5.9% of C12 on C12 at 1 GeV/u |
| `G4FTFParameters`; `G4LundStringFragmentation`, `G4VLongitudinalStringDecay`, `G4HadronBuilder`, `G4FragmentingString`; `G4ExcitedStringDecay`, `G4SampleResonance`, `G4ExcitedString`; `G4FTFParticipants`, `G4DiffractiveSplitableHadron`, `G4DiffractiveExcitation`, `G4ElasticHNScattering`, `G4FTFAnnihilation`, `G4FTFModel`, `G4VPartonStringModel`, `G4TheoFSGenerator` | FTFP: the tuned parameters, the Glauber participants, the excitation and annihilation that make the strings, the Lund fragmentation, the string decay and the generator (P11, P11b) | `test_ftf_params`, `test_ftf_lund`, `test_ftf_strings`, `test_ftf_model` | 152,576 exact comparisons, worst 4.4e-16, 4,920 rows refused by name; 70,555 comparisons of which 26,400 are draw counts and 889 statistical; 11,254 over the string-decay layer. The model above them (P11b): 12,365 exact comparisons at 0 under the cycle engine and 23 statistical rows over 24 cases of 20,000 events, four of them at 200,000, worst 4.13 σ; the whole `ftf::apply_yourself` is 255 registers and an 864-byte frame. P11c added the ion arm through `PropagateNuclNucl` (alpha to Fe56 at 3-20 GeV per nucleon on six targets: 7,081 final states with baryon number and charge exact on every one), `AdjustNucleons` with its sub-GeV residual algorithm, the lambda branch of `G4HadronNucleonXsc` (3,400 points exact) and the strings of the anti-nucleus projectiles. P11d gave the model a caller-side entry contract, `ftf/ftf_entry.cuh`: a host-built workspace pool of 329,816 bytes per thread in flight, a handle a kernel thread takes one slot of, refusal by name past the last slot, proved from outside in `test_ftf_entry` (7,563 events, baryon number and charge exact) - and writing it found an ion beam that returned its primary with no secondaries (RISK V146). P11d then wired `DecayStrongResonances` - `G4KineticTrack::Decay` over the string products through `bic/kinetic_decay.cuh` - and the 96-point generality sweep went from 52 refused points to **none**: 99.1% of ion events and 100% of sub-GeV anti-nucleon events run, with baryon number and charge exact on every one. With the track list at 512, 99.8% of ion events run and the 66 overflows left in 36,000 all sit at one point, Fe56 on Pb207 at 20 GeV per nucleon; the two anti-Xi(1530) codes are in the decay closure now. The entry contract's sizes are compile-time constants with `static_assert`s (RISK V167) and an over-capacity ion is refused by name in one attempt (V168). **Refused by name**: that one grid point's overflow, and the anti-nucleus hand-over in `PropagateNuclNucl` |
| `G4CascadeInterface`, `G4InuclCollider`, `G4IntraNucleiCascader`, `G4NucleiModel`, `G4ElementaryParticleCollider` with the 34 channel classes and `G4CascadeChannelTables`, `G4TwoBodyAngularDist`, `G4MultiBodyMomentumDist`, `G4LorentzConvertor`, `G4CascadeRecoilMaker`, `G4CascadeCheckBalance`, `G4CascadeCoalescence`, `G4CascadeDeexcitation` with `G4NonEquilibriumEvaporator`, `G4EquilibriumEvaporator`, `G4Fissioner` and `G4BigBanger`, `G4PreCompoundDeexcitation`, `decayTrappedParticle` with seven hyperon decay tables added to P4's | the Bertini cascade, whole: the two instances QBBC builds, one handing its residual to PreCompound and one to Bertini's own evaporators (P10, P10b, P10c) | `test_bertini_data`, `test_bertini_collide`, `test_bertini_cascade`, `test_bertini_deex`, `test_bertini_apply` | 858,362 channel-table values bitwise; 565,916 cascade-step comparisons at 8.4e-15; the whole `ApplyYourself` over 95 cases and 190,000 events, 22,535 statistical comparisons with 0 failures (multiplicity 3.22 σ, species yield 4.45 σ, spectra 4.90 σ at worst); 255 registers and an 11,872-byte frame, 10,160 of it P6's de-excitation. **Refused by name**: `kFate` in 11 events of 190,000, K0S/K0L (no INUCL type code, RISK V139), `rescatter`/`Propagate` (the FTFP hand-in), muon absorption (P12), the anti-hyperon decays |
| `G4HadronStoppingProcess`, `G4ElementSelector`, `G4EmCaptureCascade`, `G4MuonMinusBoundDecay`, `G4MuonMinusCapture`, `G4HadronicAbsorptionBertini`, `G4HadronicAbsorptionFritiof`; Bertini's `generateSCMmuonAbsorption` with `G4GDecay3` | the at-rest processes of `G4StoppingPhysics` as QBBC configures them: what a stopped μ⁻, π⁻, K⁻, Σ⁻, Ξ⁻ or Ω⁻ does (P12) | `test_stopping` | the element selection and the muon decay-rate table exact; the atomic cascade's draws and gammas exact with energies at 1.4e-15; the whole chain over 8 species × 5 materials × 20,000 events, statistical, water capturing on oxygen 69.0% where the bare Fermi-Teller law says 80.0%; 255 registers and a 13,456-byte frame. P12b then wired the Fritiof arm through FTFP's entry contract: of 1,000,000 anti-baryon and anti-nucleus captures, 48% reach a real final state, 40% - every anti-nucleus - return the primary at the refused anti-nucleus hand-over, 3.7% met the resonance-decay refusal P11d has since closed, and 8.3% are P6 interface refusals, each named; the atomic cascade's gammas are asserted to survive it (1,080,164 points). **Refused by name**: the anti-nucleus hand-over, those P6 refusals, and 13 Bertini refusals in 600,000 events, Ω⁻ on lead and carbon |
| `G4PhotoNuclearCrossSection` and `G4GammaNuclearXS` above 130 MeV, `G4ElectroNuclearCrossSection`, `G4KokoulinMuonNuclearXS`; `G4LowEGammaNuclearModel` into PreCompound, Bertini's photon arm and `G4LightTargetCollider`, `G4ElectroVDNuclearModel`, `G4MuonVDNuclearModel`; the four `G4HadronInelasticProcess` instances of `G4EmExtraPhysics` | the photon, electron, positron and muon on a nucleus, as QBBC configures them - read off the constructed processes, not the source: the photon's high-energy generator is QGS, not FTFP, and QBBC builds six Bertini instances (P13) | `test_emextra_config`, `test_emextra_xs`, `test_emextra_models` | 37 configuration rows and 7 windows asserted; 34,995 cross-section comparisons exact (worst 7.2e-16), P2's gamma gap above 130 MeV closed; the campaign over 126 cases at 20,000 oracle and 200,000 port events each, 5,191 comparisons in twelve buckets, worst 3.46 σ; lepton probe 255 registers and a 2,544-byte frame, photon 255 and 10,592. P19 then wired all four processes (2.1.16): the photon's inside the gamma general process on Geant4's selection uniform, the leptons' as discrete processes, through two drain kernels of their own (11,936 and 4,112 B frames); the six photon and electron beams of the sweep sit inside 3 σ with nothing inactivated on the Geant4 side and 0 refusals, and the 6 MeV gamma gate pays 2.7% (V210). **Refused by name**: QGS for the photon above 3 GeV, which QBBC's general process never reaches anyway (V207); the lepton models' FTF arm at 10 GeV and above (9 of 200 interactions of a 30 GeV electron); hyper-nuclei; the light-target pion arms |

Each package's report - what is `T`/`V`/`P`, what is refused by name, what it found in Geant4 -
is in [`docs/PORTED.md`](docs/PORTED.md) sections 2.1.1-2.4 and 3, and its findings are RISK
entries V37-V45 for Phase 1, V67-V76, V91-V94, V106-V113, V148-V157, V162-V163 and V179-V184 for the
Binary cascade,
V85-V90, V98-V105, V114-V117, V145-V147, V158-V161, V167 and V168 for FTFP, V118-V141 for Bertini and
V142-V144 and V164-V166 for the at-rest processes, V169-V178 for the photo- and lepto-nuclear
processes, V185-V187 for the Gaussian every one of them draws, V188-V202 for the inelastic
wiring and the like-for-like sweep, V203 for the compiler that could not compile the ion kernel,
V204-V206 for the hydrogen target, V207-V211 for the photon's and leptons' nuclear processes, and
V212-V219 for the destroyed-nucleus branch and what measuring the alpha beams around it found in
Geant4's neutron general process, V220-V221 for the gate's split and its incremental build, and
V222-V225 for the hook projects' split per kernel and the gamma general process's zones and table 9,
V226-V229 for the strange and heavy species' cross sections, decay tables and projectiles, and
V230-V232 for the neutron's interaction count carried in 11.1.1's order, V233 for the header
split that keeps the models out of the stepping units, V234-V238 for the capacities P24 read
off Geant4's own runs, the slot they make, and the nuclear mass's four levels, V239 for the
second card: every unit compiled for the cards present with the compute_70 PTX beside them, the
Titan V's gate to the 3070's digit, what its stack reservation and the JIT path cost, and a fresh
clone built and run from this file's four commands, and V240-V244 for the strange species on
tracks: two group kernels, a Bertini hyperon that was a neutron, the derived species' splined
tables, and the two 10 GeV beams, and V245-V249 for the EM remainders: the photon on the general
process's own tables, conversion's rate past 30 GeV, the ion's along-step correction, GetA27, and
the lepton models' FTF arm refused by name, and V250-V255 for the anti-nucleon family: the
component and the elastic model exact, the hand-over's anti-nucleus arm, five species on tracks,
and the antiproton beam's +20.5% over QBBC, and V256-V258 for the Binary-frame slice: the
cascade's working lists in the slot instead of on the stack, the Binary kernel's frame from
69,920 to 15,648 bytes and the raise from 77,824 to 28,672 bytes a thread on main (the
light-ion frame sets it now), the Titan V's proton gate from 48 minutes to seconds with 6.04 GB
of its 12 left after the raise, and a run that would page refused by name instead, and
V259-V261 for the ion's spin and its delta rays: ENSDFSTATE's ground states on the device, the
form-factor rejection deviate for deviate, and the ion ledgers at zero.

#### Tables, materials and framework

| Geant4 class | what | test | worst deviation |
|---|---|---|---|
| `G4VEnergyLossProcess` + `G4LossTableBuilder` | dE/dx, range and inverse-range tables on Geant4's own grid (100 eV–100 TeV, 7 bins/decade, cubic spline, 100-substep midpoint integration) | `test_hadron_range` | see the table below |
| `G4IonisParamMat` | Zeff, Fermi energy, mean excitation, ⟨A^(−2/3)⟩ | `test_material_build` | < 1e-6 |
| `G4DensityEffectData` + Sternheimer | density correction | `test_density_effect` | 1.4e-14 absolute |
| `G4NistManager` | all 309 NIST materials | `test_all_materials` | built and checked |
| `G4Pow` | `A13`, `A23`, `powA`, `logX`, `expA` — Geant4's expansions, not `std::pow` | (used throughout) | exact |
| `G4PhysicsVector` spline | the cubic spline Geant4 interpolates every table with | `test_bragg`, `test_icru90` | < 1e-6 |
| `G4ICRU90StoppingData` | ICRU90 stopping, when enabled | `test_icru90` | < 1e-6 |

**Per-species dE/dx and range**, `test_hadron_range`, against `G4EmCalculator::GetDEDX` and
`::GetRange`: 14,100 points, 25 species, four materials, 1 keV to 10 GeV. **Every band agrees to 0.001%**, and the test fails at 0.003%. Until 2026-12-24 it did not: the
table did not join the two ionisation models at their boundary as Geant4 does, which cost up to 3.7% of dE/dx in the decade above 2 MeV, and 11 and 15% for K⁻ and p̄ in air between 1 and 3 MeV
(RISK V1043). No dose moved by more than 0.3% for it, by estimate.

#### Geometry, navigation and framework

| | test |
|---|---|
| 30 `G4VSolid` primitives + boolean operations, `Inside`/`DistanceToIn`/`DistanceToOut` against Geant4's own | `test_solids` |
| layered navigation, safety, voxel grids, tessellated meshes | `test_navigation`, `test_voxels`, `test_mesh` |
| `G4ParticleGun` position and direction sampling | `test_gun_position` |
| the Geant4-shaped API — `G4NistManager`, `G4Box`, `G4LogicalVolume`, `G4PVPlacement`, `G4MultiFunctionalDetector`, the action chain, `G4UImanager` macros | [`examples/B1`](examples/B1): Geant4's example B1 written again for this port, with the same classes and calls. Geant4's own B1 compiles unchanged too, see below |

**How much of Geant4's own example code compiles unchanged** (11.1.1, counted 2026-12-25): 133 of 328 detector classes, 145 of 251 run classes and 11 of 208 main programs. Of the
197 complete programs one does, basic B1. Most of the others need a physics list other than `QBBC`, which this port refuses by name. Compiling is all that was counted: it does not say that each class was run.
[`docs/EXAMPLES_PLAN.md`](docs/EXAMPLES_PLAN.md) lists what the others ask for.

**New for programs in the version of 2026-12-26:**

- *Copies:* `G4PVReplica`, `G4PVParameterised` and placements with a `G4Transform3D`. Each copy is searched at every step, so this is for some hundreds of copies; a large phantom is a `G4VoxelGrid` (RISK V1206).
- *Scorers read after each event,* by copy number, with `G4Event::GetHCofThisEvent` and `G4THitsMap` as in Geant4. The sums need memory for each copy and event; a run with too many copies is refused before it starts,
  with the numbers (RISK V1216). What it costs in speed has not been measured.
- *Materials:* as many as you like up to 32,767; it was 32 (RISK V1139).
- *Weighted primaries* count in the cells of voxel phantoms and are seen in step hooks too. `G4Track::SetWeight` in a step hook does not compile any more: it had no effect on any scorer (RISK V1209).
- *Calls that stopped the compiler:* `SetNumberOfThreads` (the card does the work, and the run says so once), a global field of zero, `G4UIterminal` (RISK V1208, V1218). In a program that sets a seed in every
  event, the first event's seed counts for the whole run; the events are independent of each other, and a second run with the same seeds is the first one again, as in Geant4. Its steps are the same one by one; the
  dose can differ in its sixteenth digit, because the card adds the deposits of an event in the order in which they arrive (RISK V1296).
- *A `G4Trap` whose side faces are not flat* is refused, as in Geant4; before, it became another shape without a word (RISK V1211).

**New in the version before it (2026-12-25):** weighted primaries and the biased sources of `G4GeneralParticleSource`, whose primaries are Geant4's to the last bit; the
analysis manager with histograms, profiles and ntuples in csv files, equal to Geant4's in every byte; a program's own `G4Run`, messengers and commands; aliases, loops,
conditions and arithmetic in macros; a detector, scorer or cut changed between two runs. A new gun shoots 1 GeV along +x, as Geant4's does; before it was 1 MeV along +z,
so a program that relied on that has to set both.

**Times** (RISK V1075, V974): what decays at rest waits for it now, as in Geant4. The electron of a stopped mu+ came 2.2 us too early before. Doses are not concerned, only programs that read the time.

### Particles transported

| | status |
|---|---|
| γ, e⁻, e⁺ | **transported**; the photon's nuclear process inside the general process and the leptons' as discrete processes act (P19), and inside that process the photon Rayleigh-scatters only below 2 m_e and goes to a nucleus at Geant4's own table-9 rate, as QBBC's does (P21) |
| μ±, π±, K±, p̄, deuteron, triton | **transported**: dE/dx, range, delta rays, radiative losses and fluctuations act; decay acts in flight and at rest; `hadElastic` acts on π±, K±, d and t (and on the proton and alpha) and `CoulombScat` on μ±, π±, K± and p̄ — and since P23c on p̄ too: its `hadElastic` runs on `G4ComponentAntiNuclNuclearXS` with `G4HadronElastic` below 100.1 MeV and `G4AntiNuclElastic` above, both exact against Geant4 (RISK V251-V252). **`<species>Inelastic` acts since P15** for π± and K± (the Binary cascade below 1.5 GeV, Bertini above 1, FTFP above 3, chosen as `G4EnergyRangeManager` chooses) and for d and t (the light-ion reaction: its fusion arm below 50 MeV per nucleon and, since P9e, `Interact` above it). The antiproton's `anti_protonInelastic` is FTFP at every energy on the same component since P23c, and a stopped antiproton annihilates through `G4HadronicAbsorptionFritiof`'s arm (RISK V253). A stopped μ⁻, π⁻ or K⁻ is **captured** rather than decayed, which is what `G4HadronStoppingProcess` does — its at-rest interaction length is zero and pre-empts `G4Decay`; `muonNuclear` acts on μ± (P19) |
| neutron, π⁰ | **transported** by the neutral kernel, and the neutron now INTERACTS: one discrete interaction length off `G4NeutronGeneralProcess`'s combined table per material, the sub-process from the cumulative partials on the same grid, then `G4ChipsElasticModel` on `G4NeutronElasticXS` or `G4NeutronRadCapture` on `G4NeutronCaptureXS` through PhotonEvaporation5.7's level scheme. Its B1 dose agrees with Geant4 to **+0.02%, 0.01 σ** at 500,000 events (`ref/b1hadron/stage1_README.md`). **The inelastic sub-process ACTS since P15** - the same three models a proton's does, reached through the interaction queue instead of refused by name, which closes what was this port's largest named hole (18% of the interactions in water at 10 MeV, 39% in air, 25% in bone, 51% in lead). The 10 µs tracking cut still comes first and still discards rather than deposits — 4453 neutrons of 500,000 and 3.7e-5 MeV in that run. π⁰ decays at once **Since P22 the neutron carries `G4NeutronGeneralProcess`'s interaction count across its steps in 11.1.1's order** (RISK V230-V232): the cross section is refreshed for the material the neutron is now in and the step just taken is charged at that mean free path, which is what makes QBBC's neutrons interact on the faces of denser volumes. Against QBBC as it ships the 100 MeV and 1 GeV beams read +0.64% (1.0 σ) and -0.90% (0.7 σ) where they read -41% and -37%; `G4GPU_NEUTRON_GP_ORDER=reordered` keeps the memoryless redraw for a run against a general-process-off reference, and reproduces the old numbers to every digit |
| **every real nuclide** (C12, O16, Ca40, …) | **transported** as `GenericIon` carrying its own (Z, A): the elastic recoil nucleus a charged hadron makes is a track, its dE/dx and range are GenericIon's tables scaled by `proton_mass_c2/m(ion)` as `G4ionIonisation` scales them (RISK V1066) and the effective charge squared, and it stops where a Geant4 ion stops — a few hundred keV of oxygen goes about a micrometre. Its own `ionElastic` (`G4NuclNuclDiffuseElastic` on `G4ComponentGGNuclNuclXsc`) acts (P25, RISK V267-V271: Geant4's own `PostStepDoIt` replayed exactly; it fires once per 6-30 cm of a real ion's track in B1's phantom, and in 650,000 primaries never made a recoil above the 70 keV cut); its delta rays are Geant4's, form factor and spin included (RISK V259-V261, V985). A GenericIon *primary* is fired with `/gun/particle ion` + `/gun/ion Z A` as Geant4's messenger defines them (P30, RISK V274-V277; the seeded nucleus is a fragmentation's to the bit): C12 at 12 and 48 GeV and Fe56 at 56 GeV against QBBC as it ships at -2.1, +0.5 and -1.6 sigma |
| proton, alpha | **transported**. Multiple scattering is WentzelVI for the proton and `G4UrbanMscModel` for the alpha, which is what QBBC gives each of them — the substitution named in open question 2 ended with P8e. **`protonInelastic` acts since P15**, through the Binary cascade below 1.5 GeV, Bertini 1-6 GeV and FTFP above 3, with the model chosen as `G4EnergyRangeManager` chooses it; the hydrogen target it refused until P18 (`G4BinaryCascade::Propagate1H1`, 31 of 256 interactions at 1 GeV in water) answers since, and the destroyed nucleus (`FillVoidNucleusProducts`) since P20. **`alphaInelastic` acts since P9e**: `G4BinaryLightIonReaction` fuses below 50 MeV per nucleon and runs `Interact` at or above it, and FTFP takes over from 3 GeV per nucleon. Until P9e reached this branch `Interact` was refused by name - 195 of 215 alpha interactions in water, and every alpha beam of the B1 sweep sits in that window - so the five ion inelastic processes were held off on BOTH sides of every like-for-like column; they are on on both now (docs/RISK.md V192, V198). With the destroyed-nucleus branch answered (P20) the 4 GeV alpha row reads -3.82% (2.6 sigma) at a tenth of the counts where it read +12.10%, and what parts the alpha rows at the full counts is the neutron's (V219) |
| He3 | **transported**, like the alpha: `G4ionIonisation`'s Bragg/Bethe-Bloch split through GenericIon's tables at a scaled energy, `G4IonFluctuations` with the dynamic effective charge, `hadElastic`, and `G4UrbanMscModel` multiple scattering, the model Geant4 gives it (open question 2) |
| `G4GenericIon` itself | not a particle — a placeholder definition whose tables every real nuclide reads |
| neutrinos | created and counted per event as energy carried away, never stepped - QBBC does not transport them either |
| b/c hadrons | **refused by name** at emission (`kBcHadronSecondary`), fatal as a primary. The hyperons, the anti-hyperons and K⁰L/K⁰S are tracks since P23a (RISK V240-V244) and the anti-neutron, anti-deuteron, anti-triton, anti-He3 and anti-alpha since P23c (V254: five `ParticleType`s routed by two predicates into P23a's two group kernels, no unit added; the anti-neutron's beta decay and its at-rest annihilation compete as `G4Decay` and the capture do); `G4GPU_STRANGE_TRACKS=0` refuses the strange sixteen as before. The eta and eta' are tracks since P31 (RISK V278-V282), with decay as their only process, which is what QBBC gives them; the eta' decay's rho0 and omega are decayed where they are made, as V280 records. The charm and bottom hadrons QBBC's FTF does produce (30 in 640,000 FTFP events, none on either 10 GeV beam) have no `ParticleType` |

### Not implemented

| Geant4 | what | status |
|---|---|---|
| the Binary cascade's and the light-ion reaction's capacities | **closed by P24** (RISK V235, V237): the light-ion final state holds 168, read off Geant4's own run of the campaign (its largest event is 134), and all 20,000 Fe56-on-Fe56 events at 1 GeV per nucleon run; the one 1400 MeV neutron on Pb208 past a buffer was the test's own 64-entry list, not the transport's; over the 127 campaign cases nothing is refused by capacity. What a 4 GeV alpha beam still books is secondaries of a species the particle table has no row for (P23a) | Phase 3, closed |
| Bertini's `rescatter`/`Propagate` entry (the FTFP hand-in) and `generateSCMmuonAbsorption` | what the Bertini cascade still refuses: 11 `kFate` events in 190,000, and the two entries named. K0S and K0L as projectiles run since P23b (RISK V227 reverses V139: Geant4 mixes them back to K0 or anti-K0 on a coin), and the anti-hyperon decay tables are on main | Phase 3, remaining. The cascade itself is on main ([`docs/PORTED.md`](docs/PORTED.md) 2.1.12) and P15 calls it: a nucleon or pion between 1 and 6 GeV, a kaon or hyperon below 6, and every at-rest Bertini capture |
| the anti-nucleus arm of `PropagateNuclNucl` | what the FTF model still refuses: anti-nucleus projectiles past the string stage. The 512-track list is 832 since P24 (RISK V236, read off QBBC's own FTFP at Fe56 on Pb207 at 20 GeV per nucleon) and the ion grid runs 36,000 of 36,000 | **closed by P23c** (RISK V253): the anti-nucleus arm is written; of 18,000 FTFP calls over the six anti species on H, C, O, Ca and Pb at rest and at 1 and 5 GeV per nucleon, 17,557 run to a final state and 443 are refused by name as `anti_residual_unbound`, an anti-residual that is none of the six species (the hand-over emits residuals undecayed, V236). The model runs to a final state for nucleons, pions, kaons, anti-nucleons, anti-nuclei and ions ([`docs/PORTED.md`](docs/PORTED.md) 2.1.11b); what its ion arm leaves is open question 8 |
| the anti-nucleus hand-over behind `G4HadronicAbsorptionFritiof` | what `G4StoppingPhysics` refused | **closed by P23c** (RISK V253): the "40% and 8.3%" this row used to quote were `test_stopping`'s small workspace refusing anti-nuclei on capacity, not the transport - p̄ and n̄ met no hand-over refusal in 6,000 calls before or after - and a captured antiproton now loses one unit of charge exactly as Geant4's `G4int(-0.9)` does. Every arm of the at-rest chain runs ([`docs/PORTED.md`](docs/PORTED.md) 2.1.13) and P15 calls it |
| `G4QGSModel<G4GammaParticipants>` for the photon above 3 GeV; the lepton models' FTF arm at 10 GeV and above | what `G4EmExtraPhysics` still refuses; everything below those energies is wired (2.1.16), and a QBBC photon never reaches QGS through its general process in any case (RISK V207) | Phase 3, remaining; QGS is not in this port. The lepton arm is refused by name (`kLeptoNuclearFtf`, RISK V249): the equivalent photon is strictly below the lepton's energy, so a 10 GeV lepton beam makes none, in Geant4 or here; the host test's 30 GeV electron books 9 in 200 |
| `G4GammaGeneralProcess`'s own zone totals and EM fractions (`LambdaGeneral0/2/6/10`, `ProbGeneral1/3/4/7/8/11-13`) | the tables the general process reads instead of its models, which differ from them by up to 0.43% below 2 MeV and 0.93% across the giant resonance | **closed by P26** (RISK V246): built at upload as `BuildPhysicsTable` builds them, every node of every table Geant4's to 6e-16, with conversion's vector past 30 GeV on Geant4's integral and LPM functions (the parameterisation was 2.28x off at the top); the photon reads them, and the B1 gate moved +0.140 +/- 0.045 pGy (+0.033%) toward Geant4 over five paired seeds; `G4GPU_GAMMA_GENERAL_TABLES=0` keeps the models |
| `G4UAtomicDeexcitation` and friends | fluorescence and Auger | constructed unconditionally by `G4EmBuilder`; emits only when the deexcitation flags are on, which QBBC leaves off |
| `G4VEmModel::CorrectionsAlongStep` under `if(isIon)` | the `q²(E_mid)/q²(E_pre)` correction `G4VEnergyLossProcess::AlongStepDoIt` applies to a generic ion and He3, and not to an alpha | **closed by P26** (RISK V247): applied in `step_hadron` for He3 and every real nucleus after the mean loss and before the fluctuations, 4,080 oracle rows to 2.05e-15, the largest correction a factor 0.605; it moves only steps that lose 5% or more, and the alpha, deuteron and triton are not `isIon` and never reach it |
| `G4IonTable::CreateIon`'s spin and magnetic moment | `ENSDFSTATE.dat`'s 2J and µ columns for the ground state | **closed by P26b** (RISK V259-V261): the 2,977 ground states' 2J and µ are a device table read as `CreateIon` reads them (0 mismatches against `G4IonTable::GetIon` over 13,320 nuclides), the delta-ray sampler's form-factor rejection is Geant4's deviate for deviate (8,160 draws exact; 816 Monte Carlo points, chi2 610), and `kIonDeltaRay` is at zero on every ion beam - the steps it used to book were Li6 to N14 in air below 2 MeV per nucleon, where `G4BraggIonModel` has no rejection at all. Still refused by name: a real nuclide with no ENSDFSTATE row (H4, H5, H7), which Geant4 samples on `CreateIon`'s J = 0 default; no beam reached one |
| `G4NuclNuclDiffuseElastic` + `G4ComponentGGNuclNuclXsc` as `ionElastic` | the ion's OWN elastic scattering | **closed by P25** (RISK V267-V271): wired for every real nuclide; the cross section per volume against `G4HadronicProcessStore` to 4.8e-16 at 5,112 points, `G4HadronElasticProcess::PostStepDoIt` replayed exactly under one generator over 2,728 calls, the recoil a GenericIon track. The bound that stood here (~1e-9 per recoil, a metre of mean free path) was wrong by two to four orders: the mean free path is 55-300 mm in water, tissue and bone, so `ionElastic` fires once per 6-30 cm of a real ion's track. It still moves no sweep row by a digit (V271), because every recoil of 650,000 primaries stayed under the 70 keV cut |
| materials with a base material: `BuildMaterialWithNewDensity`, `ConstructNewGasMaterial`, `G4Material(name, density, base)` | another density of a known material | the run is refused, and the message says what to write instead; the lines are under this table. **That is worth doing in a Geant4 program too:** Geant4 scales the loss of the known material with the density, and in lung of 0.26 g/cm3 the dose of 10 MeV electrons is then 8 to 12% too low over the first 12 cm and nearly double at 17 cm, in 11.1.1 and 11.5.0 (RISK V1302) |
| `/score/` commands (scoring meshes), `G4VUserParallelWorld` | cells laid over the geometry to score in, and a second geometry beside the first | none. A `/score/` command is unknown and stops the macro, and a program with a parallel world or a `G4ScoringManager` does not compile. Cells to score in are a `G4VoxelGrid` with a scorer such as `G4PSEnergyDeposit3D`; it is a volume with materials of its own and cannot be laid over other solids |
| `G4PhantomParameterisation`, `G4VNestedParameterisation` | Geant4's classes for the cells of a CT | a program that has one does not compile. The port's phantom is a `G4VoxelGrid`, whose steps are Geant4's with `SetSkipEqualMaterials(false)` (RISK V1244) |
| Penelope, PAI, Goudsmit-Saunderson, Livermore polarised, DNA, adjoint, PIXE, optical, transition radiation | alternative and specialist models | none are in QBBC's chain |

Lung of 0.26 g/cm3 without a base material, the same lines here and in Geant4:

```cpp
G4Material* known = G4NistManager::Instance()->FindOrBuildMaterial("G4_LUNG_ICRP");
G4Material* lung = new G4Material("Lung_0.26", 0.26 * g / cm3, 1, known->GetState());
lung->AddMaterial(known, 1.);
lung->GetIonisation()->SetMeanExcitationEnergy(known->GetIonisation()->GetMeanExcitationEnergy());
```

A class-by-class inventory of all three Geant4 process trees — 568 electromagnetic headers,
1,235 hadronic, 6 decay — is in [`docs/PORTED.md`](docs/PORTED.md).

### Open questions

All ten of this list are closed. **They keep their numbers**, because RISK entries, PORTED rows and
source comments cite them by number. What is not right in this version is under "Known faults of this version" at the top.

1. **CLOSED. Negative hadrons.** Two discrepancies. Geant4's own transport gave μ⁻, π⁻ and
   K⁻ a B1 dose 4.4%, 5.4% and 9.6% below their positive partners at 200 MeV while its dE/dx
   tables split the pairs by 0.02-0.23% (RISK V44). The mechanism is an interpolation rule:
   each charge pair shares one `G4hBremsstrahlung`/`G4hPairProduction`, whose `SetSpline(false)`
   is copied by `G4LossTableBuilder` into the summed range table of the second-registered member,
   so the negative's range table is linear where the positive's is a spline, and the
   range-difference long step reads it on every step at these energies. The port applies the
   same rule with `G4GPU_LOSS_TABLES=11.1.1` and the three agree with Geant4's EM-only runs to 0.49, 0.04 and 0.46 σ (RISK
   V46; `ref/chargeodd/` is the Geant4-linked program that measured it); by default it has the spline for both, as Geant4 since 11.1.2 (V1057). The second was at the
   table level: K⁻ and p̄ in air were off Geant4's `GetDEDX` by 11% and 15%
   between 1 and 3 MeV. That was the missing join of two models (V1043) and is gone.
2. **CLOSED by P8e. The ion's multiple scattering is live.** QBBC scatters alpha, He3, the
   deuteron, the triton and every real nuclide by `G4UrbanMscModel` and only the muons and the
   singly charged hadrons by WentzelVI, and a transported ion in this port is now scattered by
   the model Geant4 gives it: `kUrbanIonMscWired` is true. What had held it off for a package
   was not the physics but `src/host/transport_run.cu`, the single translation unit that
   instantiated all eighteen stepping kernels — `ptxas died with status 0xC0000005`,
   deterministically, in all nine arrangements RISK **V63** tried. The engine is seventeen
   translation units now, one per stepping kernel, and the five Urban species are five of them.
   The correction that came out of the split is worth more than the flag: **a translation unit
   does not get safer by being made smaller.** Four charged-meson kernels in a unit of their own
   kill ptxas where the same four inside the eighteen-kernel unit compiled fine, so V63's cliff
   faces both ways. RISK **V65** has the split, the compile times (25 min 02 s → 6 min 31 s) and
   the register table; RISK **V66** has what the substitution cost, PORTED 2.1.9 the summary.
   The number: example B1's stage-1 alpha at 840 MeV over 500,000 events goes from 12,313.6 ±
   13.0 to **12,316.4 ± 13.0 nGy** against Geant4's 12,336.9 ± 13.0 — 1.27 σ to **1.12 σ**,
   +0.023%, a fifth of a sigma toward Geant4 and not resolvable. The step counts are where the
   model shows: alpha 16.5 → 16.0, deuteron 14.5 → 14.0, He3 3.5 → 3.0, O16 1.6 → 1.0.
3. **CLOSED by P8e. The electron's `extremesmallstep` branch is on, and it is worth a seventh
   significant figure.** `G4UrbanMscModel::SampleCosineTheta` evaluates `theta0` at
   `tsmall = min(tlimitmin, lambdalimit)` and scales it by `sqrt(t/tsmall)` for a step below
   that, and takes the tail parameter `u` from `log(tsmall/lambda0)` rather than from
   `log(tau)`. Both halves have been in `em::urban_sample_cos_theta` since P14b generalised it;
   what the lepton path lacked was the THRESHOLD, which it passed as zero, and `step_lepton` now
   passes `min(tlimitmin, lambdalimit)` off the tlimitmin **the track carries** — frozen by
   `urban_step_limit` at the last boundary, exactly as Geant4 holds its member, and a different
   number from one recomputed at the sampling site. The `min` is load-bearing in exactly the
   material B1's world is made of: in water and bone `tsmall` is `tlimitmin`, 3–8e-4 mm, and in
   AIR at 1 and 6 MeV `tlimitmin` runs past `lambdalimit` and the 1 mm cap takes effect.
   Measured, five seeds of the 2,000,000-event gate with one `constexpr` different: the largest
   movement is **0.0023 pGy**, 0.0026 of the 0.87 pGy that run's own rms gives it, and the mean
   over five is **−0.00036 ± 0.00053 pGy** — the port is 1.25138 σ from Geant4 before and
   **1.25195 σ** after. So V62's
   "it moves every lepton number including B1's gamma dose" is true and is what P14b rightly
   protected — the gate is not bit-identical across this flag — but the size of it is the
   seventh digit: the branch fires on about one lepton step in 10⁵ of B1's shower. It is
   Geant4's code and it leaves the port inside the same statistics, so it is on. RISK **V66**.
   The ion path has had it all along, where `tsmall` is the constant 1e-7 mm that `fMinimal`
   never recomputes.
4. **CLOSED by P15. The neutron's inelastic sub-process acts.** The first
   like-for-like with a hadronic-chain process wired — decay — put every positive hadron within
   two sigma of Geant4 with elastic inactivated on both sides
   (`ref/b1hadron/stage1_compare.ps1`). P8b added the isotope abundances that `SampleZandA`
   needed and wired `hadElastic` for every charged hadron Geant4 gives one to, and `CoulombScat`
   for e± above 100 MeV and the singly charged hadrons; P8d wired the neutron general process,
   so the Geant4 side of stage 1 now inactivates nothing but the inelastic processes, the
   at-rest captures, the four radiative processes and the lepto-nuclear ones. The neutron's own
   row needed a second reference binary and a finding to get one — RISK V60: the flag that makes
   its three processes one is set in a CONSTRUCTOR and has no UI command, so
   `ref/b1neutron/b1neutron.cc` is Geant4's own example B1 with one line added. What is left is
   the inelastic final state itself, and **P15 wired it**: the sub-process is still selected
   from `G4NeutronGeneralProcess`'s combined table by the cumulative partials, and the final
   state now comes from the same three models a proton's does - the Binary cascade below
   1.5 GeV, Bertini 1–6 GeV, FTFP above 3 - through the interaction queue. The neutron is no
   longer killed with its kinetic energy deposited locally, which was never what Geant4 does
   with it and which was worth 18% of the interactions in water at 10 MeV and 51% in lead.
   What was left in its place, a nucleon on a HYDROGEN target - `G4BinaryCascade::Propagate1H1`,
   two atoms in three of water - P18 answered: the ledger name `kBinaryHydrogenTarget` is retired,
   and the 1 GeV proton beam reads -0.6% of Geant4 where it read +14% (RISK V206).

   **It acts in the final stage only, and since V1126 that is the default.** Until then every
   program that did not ask for it ran in stage 1, where a neutron does not react inelastically and
   a stopped pi-, K- or mu- decays instead of being captured. docs/RISK.md V194, V1126.
 5. **CLOSED. Electrons and positrons above 100 MeV.** On 2026-12-25 the 1 GeV electron beam in B1 with water, 16 million electrons, is +0.02 ± 0.04% from Geant4 11.1.1 (RISK V1069), and in bone +0.1 ± 0.2%.
   Changed since the -0.39% below, each a place where the port was not Geant4 to the line: the element of a bremsstrahlung photon (V1050), the coarse table of single scattering (V1061), the kept
   majorant of the integral approach (V1065). How much of the -0.39% each was has not been taken apart. The history: the B1
   sweep of 2026-09-11 (docs/B1_SWEEP.md) put a 1 GeV electron beam through B1 for the first
   time and the port deposited 46% of Geant4's dose: the e+- range table stopped at 100 MeV and
   clamped, so a higher-energy electron's excess vanished after its first step (RISK V64). P14c
   rebuilt the table on Geant4's own grid - 100 eV to 100 TeV, one per species - and dispatched
   `G4eBremsstrahlungRelModel` above 1 GeV (docs/B1_SWEEP.md). P14d then turned on
   `G4WentzelVIModel` for e± above 100 MeV — transcribed and oracled by P14c, and held switched
   off for one package by a compiler rather than by physics, because `transport_run.cu` did not
   survive ptxas with it instantiated (V63's wall on the other stepper, RISK V83). Two further
   defects were underneath the ceiling and neither was reachable from above the old floor:
   `G4MollerBhabhaModel`'s low-energy extrapolation was a constant where Geant4 has a function,
   and every positron in this port was reading the electron's range table (RISK V77). A third,
   RISK V82, was found by the device energy balance the fix came with: `step_lepton` was
   splitting the continuous loss and depositing only the collision half. **The 1 GeV B1 row went
   from -53.96% to -0.39%** (154.9 sigma to 2.8), the WentzelVI half of that being +0.201% of
   the row, and B1's 6 MeV gamma gate is identical across the msc switch to every printed digit
   and every one of its 25,993,577 track-steps. What is still open under it: the remaining
   -0.39%, for which the DISCRETE rates are the largest named candidate — this port draws them
   from the models rather than from `G4VEnergyLossProcess`'s lambda tables and its integral
   approach (RISK V78) — while `extremesmallstep` (RISK V62) is now EXCLUDED by measurement, at
   one part in 240,000 of the same row (RISK V95). P26 measured the table half (RISK V248): the
   e+- lambda tables agree with the models to 1e-5 (eIoni) and 0.05% (eBrem) below 1 GeV, so the
   tables are not the residual and the integral approach is the remaining candidate; above 1 GeV
   `G4EmCalculator`'s own model column is unstable - 7% apart in one run - so nothing is claimed
   there. And the 100,000-event statistics the sweep
   uses for this beam are not enough for either side: Geant4's own reference moves 2.3 sigma of
   its own quoted rms between 100,000 and 1,000,000 events, because the dose a 1 GeV shower puts
   in that trapezoid is heavy-tailed. **Closed by P14d**: a lepton fired through a VACUUM used to
   be killed on its first step, because the range there is so long that `range - step_len` is a
   no-op in double and the port computed its continuous loss by inverting that difference
   (RISK V84). It is `G4VEnergyLossProcess::AlongStepDoIt`'s own shape now — `length × dE/dx`
   first, the inversion only above `linLossLimit` — so a 20 MeV electron fired through the
   depth-dose harness's vacuum world reaches the water with its energy (0.0000% → 99.2390%
   contained) and the electron shower curve in the table above exists at all. It cost the gamma
   gate −0.071 ± 0.0045 pGy, 0.0166% (RISK V96). What that opened instead is RISK V97, small
   and pinned: a positron that LEAVES the world is annihilated on the way out, emitting
   1.022 MeV of photons outside it that nothing scores.

 6. **CLOSED by V1126: the final stage ships.** `HadronicStage::kStage1` is scaffolding from P8: a neutron
   carries `hadElastic` and `nCapture` as two separate processes, and a stopped negative hadron
   decays. It exists because Geant4 can be made to match it - `ref/b1neutron/b1neutron.cc` is
   example B1 with `SetEnableNeutronGeneralProcess(false)` added, and the three at-rest captures
   inactivated by name - and because for most of this port's life the third sub-process and the
   capture did not exist to select. They both exist now (P12, P15), so the configuration that
   matches the physics list this is a port OF is `kFinal`: QBBC's own constructor sets
   `SetEnableBCParticles(true); SetEnableNeutronGeneralProcess(true);`.

   Every program starts in `kFinal` now. Stage 1 stays as a partner for comparisons
   (`G4GPU_HADRONIC_STAGE=stage1`, `TransportEngine::SetHadronicStage`); a run in it says so in its
   first lines, and a value that means nothing is named. docs/RISK.md V194, V1126.


 7. **CLOSED by P22. Geant4 charges a neutron's boundary step at the next material's mean free
   path, and since P22 so does the port.**
   `G4NeutronGeneralProcess::PostStepGetPhysicalInteractionLength`
   calls `CurrentCrossSection(track)` for the material the neutron is in NOW and only then
   subtracts `previousStepSize/currentInteractionLength`, so the step just taken is charged at the
   new material's mean free path; `G4HadronicProcess` and `G4GammaGeneralProcess` charge it at the
   one it was taken with and refresh after. A neutron has no continuous process, so every step it
   survives ends on a boundary, and water charged at bone's mean free path sends neutrons into B1's
   trapezoid with their interaction lengths used up. The port draws a fresh length every step,
   which is the second order. P20 measured it with `ref/b1ngp`, Geant4's example B1 on QBBC's own
   constructor list with that one ordering as a switch: with the stock class it reads exampleB1's
   dose to every digit (123.873 nGy for a 1 GeV neutron, 664.032 for a 4 GeV alpha), and reversed
   it lands on the port (76.996 against the port's 78.435; 647.871 against 646.782, 0.4 sigma).
   Against QBBC as it ships the port reads -36.7% on the 1 GeV neutron beam and -40.8% on the
   100 MeV one, and every neutron row before P20 was compared against Geant4 with the general
   process OFF (`ref/b1neutron`), so none of them tested this. The order is unchanged in 11.5.0.
   Matching it means carrying the interaction length on the neutron's track in `step_neutral` and
   re-measuring every neutron row: a package of its own (RISK V219).
   P22 did exactly that (RISK V230-V232): two fields on the neutron's track carry the count and
   the length it was drawn with, cleared where Geant4 clears them, and a switch keeps today's
   order. Against QBBC as it ships the 100 MeV neutron reads +0.64% (1.0 σ) and the 1 GeV one
   -0.90% (0.7 σ); the 4 GeV alpha, the deuteron and the He3 close to inside 1.0 σ at the full
   counts; the 840 MeV alpha stays at -0.85% (3.2 σ), which is the ion-inelastic chain, not this.
   The track state grew from 248 to 264 bytes, the pool holds 6.3% fewer tracks, and the gamma
   gate's event loop did not slow.
   Since V977 the repaired order is the default again, by the decision to repair this fault; `G4GPU_NEUTRONS=11.1.1` keeps 11.1.1's.

 8. **CLOSED by P29. FTFP's ion arm left a quarter to a third fewer secondaries than QBBC's
    because its two residuals were handed on undecayed** (RISK V236 found it at P24's grid; P28's
    de-excitation closed it, measured by P29 as V272-V273). At all five heavy points of the ion grid - 86.4 per event against Geant4's
    141.2 for C12 on Pb207, 191.2 against 256.5 for Fe56 on Pb207 at 20 GeV per nucleon - the
    string products and the decayed list agree with Geant4's to a few per cent, so what is
    missing comes after the decay pass, in `PropagateNuclNucl`'s capture into the two residuals
    or their de-excitation. Nothing before P24 compared the ion arm with Geant4 beyond baryon
    number and charge, which a residual that keeps what should have evaporated still satisfies.
    It wants a package of its own, with the per-species rows `ftf_modelstat` gives the hadron arm.
    P28 (RISK V264-V265) put the residual's de-excitation into `PropagateNuclNucl`'s path too, which
    is where this deficit was placed. P29 re-measured the grid on the same instrument, 500 events a
    point and 2,000 at the corner: the mean final state is 259.2 against Geant4's 256.5 for Fe56 on
    Pb207 at 20 GeV per nucleon (+0.48 sigma), 142.9 against 141.2 for C12 on Pb207 (+0.30), every
    point inside one sigma, and with the residuals handed on whole the port's old column comes back
    to the digit. Per species (`tests/test_ion_arm.cu`, 16 groups at five points), 171 comparisons
    and none past 5 sigma, the worst the triton at C12 on Pb207 at -2.6; undecayed, 87 of them fail,
    gammas at -44.7 sigma and alphas 0.009 an event against 1.18. The capture arithmetic of
    `PropagateNuclNucl` was never the gap. The four ion sweep rows cannot move: their primaries are
    below 1 GeV per nucleon and QBBC's ion FTFP starts at 3, so alpha_840's -2.9 sigma stays with the
    light-ion reaction. The beam that would exercise this arm, a real nuclide above 3 GeV per
    nucleon, waits on a gun that carries a nuclide.

  9. **CLOSED by P28. The two 10 GeV beams sat above QBBC because FTFP's residual nucleus was
    never de-excited** (RISK V244 found the excess at P23a's beams; V264-V266 closed it). Example B1, 500,000 events, against Geant4 11.1.1 QBBC as it ships: the 10 GeV
    proton +20.4% (+38.8 sigma), the 10 GeV pi+ +5.4% (+12.9 sigma); with the strange species
    refused, as before P23a, +19.6% and +3.9%, so the strange tracks move the rows by +0.7% and
    +1.5% and are not the excess. The 1 GeV proton agrees to +0.06%, and Geant4's EM-only and QBBC
    rows agree within 0.2%, so hBrems/hPairProd are not it; what the port still loses on these
    beams - the eta and eta', which have no `ParticleType` - lowers its dose. These are the first
    beams above 4 GeV per nucleon this port has run (the sweep's highest is alpha_4000), and the
    10 GeV proton's interactions are FTFP's (3 GeV up). Not diagnosed; it wants a package of its
    own, a step tape against Geant4 on the 10 GeV proton first.
    The cause (V264): `G4GeneratorPrecompoundInterface::Propagate` ends with the residual's
    de-excitation, and the port's hand-over stopped before it - the residual was emitted whole at
    mass M0+E* and `fill_result_into` turned E* (294 MeV for the 10 GeV proton on O16, 534 on
    Ca40) into the residual ion's kinetic energy, deposited within microns. With the residual
    de-excited as Geant4 de-excites it (V265: 1,540 species comparisons inside 5 sigma, 464 of
    them past it before), the 10 GeV proton is 2.11791 +/- 0.00614 uGy against Geant4's 2.12290
    with the eta and eta' dropped on both sides (-0.24%, -0.6 sigma) and the 10 GeV pi+ 1.62469
    +/- 0.00441 against 1.63668 (-0.73%, -1.9 sigma); against QBBC as it ships they sit -1.3% and
    -3.3%, which is the eta and eta' share of Geant4's own dose on these beams (1.1% and 2.5%):
    the `ParticleType` gap of V240, not an excess (V266). The 1 GeV proton and the B1 gate did not
    move by a digit. P31 then gave the eta and eta' tracks (V278-V282), and against QBBC AS IT
    SHIPS the 10 GeV proton is 2.15246 +/- 0.00621 uGy against 2.14589 (+0.31%, +0.75 sigma) and
    the 10 GeV pi+ 1.67198 +/- 0.00453 against 1.67928 (-0.43%, -1.14 sigma), with the ledger's
    no-row group at zero. Nothing is dropped on either side any more.

  10. **CLOSED by P28. The antiproton beam sat +20.5% above QBBC for question 9's reason: the
     residual of every FTFP final state carried its excitation as kinetic energy** (RISK V255
     found the excess at P23c's beam; V264-V266 closed it). Example B1, 200,000 antiprotons of 1 GeV: Geant4
     QBBC as it ships 623.26 +/- 2.59 nGy; Geant4 with the antiproton's three hadronic processes
     inactivated 239.60; the port before P23c 239.34 (its EM transport was right and the whole gap
     was hadronic); the port after 751.09 +/- 3.95, +20.5% and +27 sigma. The port's hadronic
     share is 512 nGy against Geant4's 384 (+33%). The cross sections are exact (V251), the elastic
     final state is replayed exactly (V252) and the per-interaction rates match within 1.5 sigma,
     so what is left is the final state of FTFP's annihilation, in flight and at rest, and its
     transport. The same sign and size as question 9's 10 GeV excess, which is also FTFP's: one
     package should take both, a step tape against Geant4 on the 1 GeV antiproton first, since it
     is the cheaper beam and its interactions are all FTFP's.
     The tape (V264) on 20,000 antiprotons: 10,868 FTFP interactions, 89.6% in flight at 900-1000
     MeV and 1.6% at rest, the residual's mean excitation 164 MeV in flight and 36 at rest, all of
     it booked as an ion's kinetic energy before the fix and spent on evaporation after. The beam
     after (V266): 595.215 +/- 2.488 nGy against Geant4's 590.583 with the eta and eta' dropped on
     both sides (+0.78%, +1.3 sigma), and -4.5% against QBBC as it ships, the eta and eta' share of
     Geant4's dose on this beam being 5.2%. With the eta and eta' as tracks (P31, V278-V282) the
     beam is 622.679 +/- 2.583 nGy against 623.26 as it ships: -0.09%, -0.16 sigma.


---

## Building

Windows, CUDA 12.9 - the tree is built and gated with nvcc and ptxas 12.9.86, as the portable toolkit
`setupenv.bat` looks for under `D:\cuda129` (docs/RISK.md V203: CUDA 11.6's ptxas crashed on the
stepping kernels and could only compile one of them unoptimised) - and an NVIDIA GPU of compute
capability 7.0 or above, which `setupenv.bat` detects and compiles for (see "A fresh clone" below;
`G4GPU_ARCH` set beforehand overrides it). Volta is the floor: the kernels take `__grid_constant__`
parameters.

```
setupenv.bat        # MSVC + CUDA on PATH
build_all.bat       # the physics gate: engine, dose drivers, example B1, 160 tests, the dose checks
build_extras.bat    # the rest: viewer, GUI, hook projects, 25 tests, both selftests, the generated project
```

Individual pieces:

```
build_engine.bat            out\transport_run.lib - one translation unit per kernel, plus the
                            interaction pool's builder (the one unit with the models' host code)
build_view.bat              the OpenGL viewer
build_gui.bat               the geometry builder
examples\B1\build.bat       example B1
tools\quick.ps1 -List       what the targeted test runner can run
```

To regenerate the oracle you need a Geant4 11.1.1 install; point `ref/oracle/run.bat` at it,
then `ref\dump\build.bat && ref\oracle\run.bat`.

### A fresh clone, on another machine

What the build needs: Windows 10 or 11 (the build is batch files and PowerShell; only example
B1 has a CMake file); Visual Studio 2019 or 2022 with "Desktop development with C++"
(`setupenv.bat` finds either through vswhere and prefers 2019, the compiler this tree is gated
with; CUDA 12.9 accepts MSVC 14.29 through 14.4x); a CUDA 12.x toolkit with `nvcc` on the PATH
(12.9 is what every number here was made with; 11.x cannot compile the stepping kernels,
docs/RISK.md V203, and 13.x dropped Volta); an NVIDIA driver that supports CUDA 12 (R525 or
later); an NVIDIA GPU of compute capability 7.0 or above; and 64 GB of RAM, because the build compiles
six units side by side and the largest take 5 to 8 GB each (docs/RISK.md V1240). With 32 GB set `G4GPU_COMPILES=3`, with less 2
(or 1) first. The nine units with the nuclear reactions are compiled with ptxas options that keep them
at minutes and below 2 GB; without those options one of them did not finish in two hours. On such a unit
ptxas 12.9 can also write wrong jump tables, so the build reads the tables of every unit it compiles
this way and refuses a wrong one (docs/RISK.md V942).
`setupenv.bat` asks `nvidia-smi` which cards are present and compiles for exactly those - an
H100 gets sm_90 and nothing else - plus the compute_70 PTX, so the same binary also runs on any
other card from Volta up (docs/RISK.md V239 measured what that first-launch JIT costs; it was measured
before the reaction units grew, and the driver does not know their options, so the first start on another
kind of card may now take hours: build for the card you run on). A card
this tree has never been compiled for is a ptxas run nobody has gated: `build_engine_unit.bat`'s
-O ladder catches a ptxas that dies and says so. **The engine is proven on the Titan V (sm_70) with
CUDA 12.9.86 only.** NVIDIA lists a fault in its compilers from 12.8 on that can give wrong results in
deeply nested branches and names no architecture for it; on the Titan V whole nuclear reactions and
single steps of every kernel agree with the same code on the CPU (docs/RISK.md V1128, V1129, V1180).

What a run needs: five Geant4 11.1.1 datasets, which are not in this repository - G4EMLOW8.2,
PhotonEvaporation5.7, G4PARTICLEXS4.0, G4ENSDFSTATE2.3 and RadioactiveDecay5.6, from Geant4's
dataset downloads (geant4-data.web.cern.ch/datasets) - unpacked into one folder named by
`G4GPU_DATA_DIR`. The Geant4 variables (`G4LEDATA`, `G4LEVELGAMMADATA`, `G4PARTICLEXSDATA`,
`G4ENSDFSTATEDATA`, `G4RADIOACTIVEDATA`) work too, and a Geant4 install's `share/Geant4/data` is
such a folder. A run that cannot find a file says which and where it looked.

Then:

```
setupenv.bat
build_engine.bat                 # the 31 engine units; about an hour per kind of card
examples\B1\build.bat
examples\B1\exampleB1.exe -n 100000
```

The gate, `build_all.bat`, needs one more thing: `ref/oracle`, about 1 GB of tables dumped from a
Geant4 11.1.1 install by `ref/dump`, which every test compares against (`ref/oracle/run.bat` is
how). Without a Geant4 install the engine, the drivers and the examples build and run; the tests
do not.

## Running

```
examples\B1\exampleB1.exe -n 2000000        # batch
examples\B1\exampleB1.exe run1.mac          # macro
g4view.exe                                  # OpenGL viewer, tracks and dose
g4builder.exe                               # geometry builder; writes a compilable project
```

Every run has all of QBBC's nuclear physics. In releases up to commit f7a4888 that had to be asked for
with `G4GPU_HADRONIC_STAGE=final`; without it neutrons did not react inelastically, and stopped
negative pions, kaons and muons decayed instead of being captured.

The flat cascade pools take 1.4 GB of the card. They are built only for a beam that gains by them:
not for photons, electrons, positrons and muons, nor for protons and neutrons up to 30 MeV and charged pions up to
10 MeV. The output names the choice. It changes the speed and not the physics (RISK V1126, V1008).

**A card with little free memory** gets a smaller batch, also when you named one, and the run says so
at its start. On a Titan V with 11, 8, 6, 5, 4 and 3 GB free, protons of 200 MeV, neutrons of 14 MeV
and photons of 30 and 6 MeV all ran, with batches from 2.3 million down to 56 thousand events. The
doses of the neutrons and photons are the same digits at every size. On a card
of 5 to 8 GB the pools that speed up nuclear reactions are made smaller (RISK V1028); where they do not fit, such a beam is slower, with the same physics. If there is
no room for a nuclear reaction at all, a line at the start says that such a run will be refused; a beam
without reactions still runs. A card that really is smaller has not been tested (docs/RISK.md V1127).

**Large runs on the whole card.** Sixteen beams that stopped for lack of memory at the default settings (for example 3.2 million kaons of 1 MeV, or
4 million electrons of 10 GeV in water) finish now: the engine loads its code first and divides what is left.

### When a run stops

A run that cannot give a right answer prints no dose, says why, and ends with an exit code that is
not 0:

| exit code | meaning |
|--:|---|
| 1 | the card or CUDA reported an error; "the card stopped without a reason (719)" is one of these |
| 2 | the input was refused: a geometry, a setting or a data file the engine cannot take |
| 3 | tracks were lost or could not be followed: the track pool overflowed, tracks that got nowhere were given up with more than 1e-5 of the beam's energy, a particle has no kernel, or a physics table is missing |
| 4 | a number was not finite (NaN or infinite); the event is named, so it can be run again |
| 5 | a random stream was used up, which means a loop that does not end; event and track are named |

The check behind code 5 costs about 1% of the photon rate (RISK V1121, V1123).

### Very long runs

There is no practical limit on the length of a run: every event has random streams of its own, also
past 4.3 billion events. Within one event, two tracks can still draw the same numbers: for 5,000
tracks that happens in 3 events of 1,000, and in an event of 4 million tracks about 1 track in 1,000
has such a twin. The mean dose is not affected. In runs made up to commit f7a4888 tracks of different
events could share numbers too, and in very long runs the printed error was too small: by calculation
up to 1.41 times for a billion 6 MeV photons in one run (RISK V1122, V1123).

## Step-level scoring

Geant4 calls `UserSteppingAction` once per step of every track. This transport runs about
3x10^7 track-steps per second, so a host callback per step would cost more than the physics.
The `G4UserSteppingAction` here is therefore handed an **aggregate** - one pseudo-step per
volume per event - and [`src/g4/G4Step.hh`](src/g4/G4Step.hh) says so in as many words: a
stepping action that sums gets the right answer, and one that does anything else does not.

That is enough for dose and useless for anything that needs a step to be a step - the kinetic
energy of a particle as it crosses a boundary, the LET of the step that deposited the energy,
a spectrum, a per-step threshold, a coincidence between volumes.

[`src/core/step_hook.cuh`](src/core/step_hook.cuh) is the general answer. A **StepHook** is a
device functor called once per real step of every track:

```cpp
struct MyHook {
  __device__ void operator()(const DeviceStep<double>& s) const {
    if (s.entered(kDetector)) { /* s.ekin_pre is the energy at the boundary */ }
    const double let = s.let();   // MeV/mm, this step
  }
};
```

`DeviceStep` carries the species, the pre- and post-step kinetic energy and position, the
deposit, the **true** path length (not the chord - MSC deflects within a step, so a LET taken
from the displacement is biased high), both volumes, the event, the track and whether the
track died on this step.

### Reduce on the device; do not materialise steps

This is the part that decides whether a step-level analysis scales. A 2M-event B1 run is
2.6x10^7 track-steps; at 104 bytes a record that is 2.7 GB - and B1 is four volumes with one
pencil beam. A patient CT or a detector with 10^5 volumes is worse by orders of magnitude, and
worse in the direction that matters: the cost grows with the amount of transport, which is the
one quantity a Monte Carlo exists to increase.

So the primitive is a reducer, `StepTally`: a fixed device array, `atomicAdd`-ed into, with the
bin and the weight both supplied as device functors of the step. Its footprint is chosen at
setup and never moves - a 200-bin LET spectrum is 1.6 kB whether it sees a thousand steps or a
trillion. Nothing about it is new here: it is what `score` and `voxel_score` in
[`src/host/transport_run.cu`](src/host/transport_run.cu) already are, and `voxel_score` already
runs at ~10^6 cells. It is also what Geant4 users do - nobody `push_back`s every `G4Step`; they
fill a histogram from `UserSteppingAction` and keep the histogram.

| question | bin | weight | memory |
|---|---|---|---|
| LET spectrum of the dose in a volume | `LogBins` on `s.let()` | `s.edep` | bins |
| dose-averaged quality factor per event | `BinByEvent` (x2) | `Q(s.let())*s.edep`, `s.edep` | events |
| fluence spectrum entering a detector | `LogBins` on `s.ekin_pre` | `1` | bins |
| dose from one species | `BinByScoreSlot` | `s.edep` if species matches | volumes |

`StepTap`, which copies whole steps out for the host to read, also exists and is the stock
instantiation - it is the one hook that answers an arbitrary question without a rebuild, it is
gated at runtime by a null pointer, and it is capped and counts what it drops. It is for
debugging and small runs. It is the one thing here whose cost scales with the simulation.

### Writing one, in the shape of a Geant4 project

A stepping action that sees real steps is an ordinary class in the project's own files, with a
base class, member data and a named method - the same shape as a Geant4 `G4UserSteppingAction`:

```cpp
class QualityFactorScoring : public G4VUserDeviceSteppingAction<QualityFactorScoring> {
 public:
  __device__ void UserSteppingAction(const G4DeviceStep& step) const {
    const G4double q = Q(step.let());               // needs a real step
    atomicAdd(&weighted_[step.event], q * step.edep);
    atomicAdd(&plain_[step.event],        step.edep);
  }
 private:
  G4double* weighted_; G4double* plain_;            // the host allocates; this only points
};
```

Two things differ from Geant4 and both are forced by the machine. The base takes the derived
type (CRTP) so the call **inlines** instead of going through a vtable - at 3x10^7 steps a
second an indirect call per step is not free. And the method is `__device__`, so it cannot call
host functions, allocate or do I/O; the host allocates its buffers and hands it the pointers,
much as a `G4VPrimitiveScorer` is given its hits collection.

The project names its hook and instantiates the engine for it, in **one** `.cu` of its own:

```cpp
#define G4STEP_HOOK QualityFactorScoring
#include "g4/G4RunManager.hh"
#include "host/transport_run_impl.cuh"
#include "hook_kernels.cuh"   // generated: declares this hook's kernels, defined elsewhere
namespace g4gpu::host { template class TransportEngine<double, QualityFactorScoring>; }
```

then `rm->SetStepHook(QualityFactorScoring(d_w, d_p, n, slot));` before `BeamOn`.

The fourth line is P8e's, and the hook class moves into a header to go with it
(`include/QualityFactorScoring.hh`, where a Geant4 project's action class lives anyway).
`build_hook_engine.bat <header> <type> <tag>` reads the engine's own kernel list, writes one
translation unit per kernel for that hook type - the stepping kernels six at a time and, since
P21, the five interaction kernels and the two drains one at a time, as the engine's own build
does - and archives them into `out/hook_<tag>.lib`, which the project links. Since RISK V233 it
also writes the one unit that carries the interaction pool's builder, so the project's own `.cu`
reads no hadronic model header: the model-carrying kernels are declared in
`host/transport_run_impl.cuh` and defined in `host/transport_run_int_impl.cuh`, which only their
units include.
Without it the project's own
`.cu` instantiates all eighteen kernels — which took three and a half minutes until the Urban
ion branch went live and then stopped compiling at all, with the same `ptxas died with status
0xC0000005` that RISK **V65** split the engine to cure. The hook is a template parameter like
any other, so a project's kernels split exactly as the engine's do.
[`tests/test_custom_hook.cu`](tests/test_custom_hook.cu) is exactly this, built and run by
`build_extras.bat`.

### What that costs, precisely

**g4gpu is not rebuilt and not edited.** The library is built once and a project compiles
against it, which is the arrangement Geant4 has. A project with a custom hook does not even
link `transport_run.lib` - it instantiates its own specialization and owns its own build.

**The times below are of September and October, when a hook had eighteen kernels.** It has 27 now, and the two hook engines of this repository took about an hour and three quarters of an hour in the last full test run.

**But the compile time does not go away, it moves.** The transport kernels are templated on the
hook, so a new hook type is a new set of kernels and something has to compile them. This is
genuinely unlike Geant4, where your project builds in seconds because the transport is already
compiled and dispatch is virtual. The price of a virtual call there is nothing against Geant4's
per-step cost; here it would defeat inlining at every one of 3×10⁷ steps a second.

What P8e changed is the *shape* of that cost, and it is measured: the project's own translation
unit now compiles in **18.4 s**, and its eighteen kernels in **347 s** as eighteen units six at
a time — against **366 s** for the engine's own seventeen. It used to be one unit of 208 s,
which is fewer seconds of CPU and was the wrong trade twice over: it rebuilt all eighteen
kernels when `main()` changed, and once the Urban ion branch went live ptxas would not compile
it at all. Now editing the hook class rebuilds the kernels and editing the rest of the project
rebuilds 18 seconds.

P21 (RISK V222) found that the seven kernels carrying the hadronic models - the five interaction
kernels and the two drains - had no unit of their own, so a project's object instantiated all
seven: 49.4 minutes of ptxas at 26.3 GB for either project in this repository, with the drains'
frames (18,672 and 19,424 B) past the 16,384-byte stepping stack, so every run raised the device
stack. Split per kernel, every frame is the engine's to the byte or 16 under it, each ptxas is
within 9% of the engine unit's, the project's own object compiles in **20 s**, and the stack is
never raised; a full hook build is about 72 minutes against 60 before, because seven heavy units
now compile per hook instead of one object with all seven inside.

Note what is *not* affected: a project using the **stock** hook links the prebuilt object and
compiles in seconds, paying one predicated load per step. The slow path is opt-in, and only for
projects that write their own device code.

The distinction is *not* C++ versus CUDA. Every project here already goes through nvcc -
example B1 keeps Geant4's exact layout and file names (`exampleB1.cc`, `src/`, `include/`) and
`build.bat` compiles them with `-x cu`. What decides whether a build takes seconds or minutes
is whether one of the project's own translation units *instantiates the kernels*. B1's files
launch nothing (`-c`, not `-dc`), so they do not.

Getting a fast project build as well would mean runtime indirection - a device function
pointer, NVRTC, or an on-device expression bytecode - each of which buys it with either
per-step performance or a great deal of machinery. None of that is here.

### What it costs, and how that is known

The hook is wired into the three stepping kernels. With the stock null-gated `StepTap`:

- B1 dose is **bit-identical** across three seeds, and the track-step counts are exactly equal.
- Throughput moved **+0.14%** on the median of six interleaved 2M-event runs, inside a ±2.4%
  run-to-run spread. There is no measurable cost.

`g4dose.exe -verify-step-hook` asserts the claim the whole mechanism rests on - that a hook
sees every step exactly once, charged to the right event - against the scorer, which counts the
same energy by a completely different route (device `atomicAdd` as the steps happen, versus a
host sum over the records afterwards):

```
sum over steps of edep                  == score_sum[0]
sum over events of (event's sum)^2      == score_sum_sq[0]
```

Both hold exactly. The check was falsified before being trusted: making the gamma kernel skip
the steps that tracks die on - 0.038% of the energy - fails it at 3.8x10^-4 against a 10^-12
gate.

## Layout

```
src/
  core/       tracks, RNG, units, particle definitions
  data/       transcribed Geant4 tables (Seltzer-Berger, PSTAR/ASTAR, Mott, Barashenkov, AME2012 masses, nuclear levels, GEM channels, ...)
  physics/    em/, hadronic/ (xs, elastic, deexcitation) and decay/ models, and stepper.cuh which orders them as Geant4 does
  geometry/   solids, boolean ops, navigation, voxels, meshes, BVH
  g4/         the Geant4-shaped API: G4Box, G4LogicalVolume, G4RunManager, ...
  host/       the transport engine, the dose driver, the viewer and builder hosts
  render/     OpenGL viewer and trajectory store
tests/        185 tests - 160 in build_all.bat, 25 in build_extras.bat; test_custom_hook is a whole project, built as a user would build one
tools/        extractors, generators, comparison scripts, quick.ps1
ref/          the Geant4-linked oracle dumper and reference programs
examples/B1/  Geant4's example B1, written again for this port
docs/         HADRONIC_PLAN.md (the port plan), RESULT.md (what is measured), RISK.md (what went wrong and why), PORTED.md (the inventory)
```

## Documentation

- [`docs/RESULT.md`](docs/RESULT.md) — every validation number and how it was obtained.
- [`docs/B1_SWEEP.md`](docs/B1_SWEEP.md) - the twelve-beam sweep against Geant4: four species, three energies each, dose and time.
- [`docs/HADRONIC_PLAN.md`](docs/HADRONIC_PLAN.md) - the QBBC hadronic and decay port: the target constructor by
  constructor, how every stage is checked, the packages and their order.
- [`docs/VIS.md`](docs/VIS.md) - the viewer: what it draws, what it costs, and how that is measured.
- [`docs/G4STEP.md`](docs/G4STEP.md) — the `G4Step`, `G4StepPoint` and `G4Track` interfaces
  method by method: what is available, what is missing, what each gap would cost, and the
  measured price of the per-track state that is already there.
- [`docs/RISK.md`](docs/RISK.md) — a log of defects found, with the reasoning that missed them
  the first time. Includes V5/V7 (the reference is a table, not a model — worth reading if you
  are porting anything against Geant4), V8 (a self-consistency test cannot see a scale error in
  its own input), and S12 (a bisect that was sound and whose conclusion was wrong).
- [`docs/PORTED.md`](docs/PORTED.md) — the class-by-class inventory.

## Licence and provenance

This port transcribes physics models from Geant4 11.1.1, which is distributed under the
[Geant4 Software Licence](https://geant4.web.cern.ch/download/license). Data tables are read
from, or extracted from, the Geant4 distribution and its `G4EMLOW`, `G4PARTICLEXS`, `G4ENSDFSTATE` and `PhotonEvaporation` datasets. Geant4 is not
vendored here; you need your own install to regenerate the oracle or build the reference
programs.
