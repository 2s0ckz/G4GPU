# Slices, step 2: the ray and the search

Plan, no code yet. Step 1 (docs/RISK.md V1270) gave the safety Geant4's own slices. Step 2 uses the same slices for speed: today `step_to_boundary` and `locate`
ask every volume of the scene, at each step and at each crossing. **It is written only if the rows below say it is worth it.**

## When it is worth it

`ref/safety/scene_rows.cu`, blocks of bone in water, 1 million protons of 150 MeV and 1 million photons of 1 MeV, with 10, 30, 100 and 300 daughters. Two numbers per
row: ns a step, and that number less the one of 10 daughters. My proposal: it is worth it if 100 daughters cost more than 1.3 times what 10 do for either particle. B1 (2
daughters) is run beside it, for it must not lose: 1% is the limit.

## Data in the scene

Nothing new on the card for daughters placed one by one or parameterised: `Volume::daughters`, `n_daughters`, `slices`, `mother`, `Geometry::daughter` and `slices` are there
since step 1. One addition: a mother cut by a `G4PVReplica` along x, y or z gets a header with one slice for each copy, which Geant4 finds by division
(`G4ReplicaNavigation`) and which the safety does not use. Rings and sectors (kRho, kPhi) have none: their copies are asked one after the other, as now.

## The functions

`step_to_boundary(g, vol, p, dir, next)` keeps its name and arguments. `resolve_after_step` gets one more, the volume that was left; else the steppers stay as they are.
Inside there are three ways, and one function `ask(i)` for a volume, so that `dist_in` stays in the kernel once:

1. **Scene of layers** (`n_daughters < 0`): the loop of today, word for word.
2. **Mother without slices**: the loop over its daughters only.
3. **Mother with slices**: `G4VoxelNavigation::ComputeStep`. Ask the daughters of the point's node, then go to the next slice along the ray (`LocateNextVoxel`), until the
   way to that slice is longer than the shortest answer so far. `SliceWalk` of step 1 holds the levels, `SeenDaughters` the ones asked. One function, not inlined, no recursion;
   about 150 bytes of stack.

`locate_from(g, left, p)` replaces the search over the whole scene after a crossing (`G4Navigator::LocateGlobalPointAndSetup`): up from the volume that was left until one holds
the point, then down, at each level only the daughters in the point's node, from the last to the first. `locate` remains for the start of a primary and for layers.

Two things of Geant4's that would save more, each to be measured alone: the way that physics leaves, handed in as the end of the walk (`currentProposedStepLength`; a
photon in small pieces of bone would gain most); and `DistanceToIn(p)` before the ray to a daughter, which spares the ray if the daughter is farther than the best so far.

## Borders that several volumes share

- **A daughter flush with its mother or with another daughter.** Today all volumes that begin within 1e-7 mm of each other are noticed, and the search decides (V1207). With slices the second
  one may be in a slice that the walk has not reached. So after every entry the search goes on downward from the volume entered, at the pushed point: cheap with slices, and no
  second distance is kept.
- **Two sisters that touch.** The track leaves the first through its own wall; the search goes up to the mother and down into the second, as in Geant4.
- **A wall of a slice is no wall for the track.** A daughter that reaches over several slices is in the list of each. A daughter that touches the slice's wall only is in the list of
  both, by Geant4's rule in `BuildNodes`, which step 1 checks to the last bit.
- **A point on a slice's wall** goes to the slice that `slice_of` gives; the next slice along the ray is found from the direction, as in `LocateNextVoxel`, so a rounding cannot
  leave out a slice.
- **Overlaps** (faults of the user's): Geant4 asks a mother's own daughters only. The port will then do so too, where it now lets the deepest volume win. A daughter that sticks out of its
  mother is seen from within the mother only.
- **Explicit layers, and phantoms whose classes have layers or are absent**: nothing changes, way 1.
- **Phantoms** (`G4VoxelGrid`): one daughter for the slices; inside it `voxel_step` as now.

## Tests

1. **Against G4VoxelNavigation's own steps.** The 200 random mothers of step 1 (placed and parameterised), turned daughters included, and three new kinds: daughters flush with each other
   and with the mother, a mother in a mother, replicas. 11.1.1 follows straight rays from the first point to the way out of the world and writes for each step its length and the volume
   and copy it enters. The port follows the same rays. Same volumes in the same order; lengths within 1e-9 mm, but for the push of 1e-7 mm a crossing.
2. **The number of daughters asked.** A solid that counts its `DistanceToIn` in Geant4, a counter in the port: the walk must end at the same slice. Only this sees a walk that goes too far.
3. **Old way against new way** on the host, 10 million rays in the scenes of layers (equal to the bit, for the code is the same) and in the others (same volume, 1e-9 mm).
4. **On the card**: B1, the row of blocks, the row of discs, ICRP110: dose within 3 sigma of the old way with the same number of events, and the time.
5. Each assertion once with its part taken out: one slice too few, no search downward after an entry, the ray's direction reversed in `LocateNextVoxel`.

## Risk

- The kernels grow by the walk. The steppers are built once with it and once without, and `ptxas` is watched with a cap on its memory; the stack is read from the cubin.
- Tracks side by side in a warp ask different numbers of daughters. With few daughters the plain loop may win; if the rows show it, way 3 begins only above a number of daughters, which is
  free to choose, since ways 2 and 3 give the same answer.
- The safety keeps step 1's rules in any case: they are physics, this is speed.
