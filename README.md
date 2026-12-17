# NeDO Cloth for Unreal Engine 5.9

A cloth solver plugin that puts [NeDO](https://github.com/zhojyu/nedo) (Neural Deformable Optimizer: Zhou, Zhou, Cao,
Macklin, Chen, 2026) inside Unreal's clothing system, next to Chaos Cloth.

**What each side brings**

- **Unreal / Chaos Cloth**: everything around the solve. The cloth is ordinary Unreal clothing data on a skeletal
  mesh: made from a section, painted in the Cloth Paint tool (Max Distance pins it and says how far it may stray),
  mapped onto the render mesh, with LODs. Bodies come from the clothing asset's physics asset (spheres, capsules,
  tapered capsules, boxes) and from any character lent with `AddClothCollisionSource`; wind from the scene's Wind
  Directional Sources, gusts included (the engine gives other cloth only the steady speed), scaled per asset by
  `WindScale` for cloth that hangs sheltered or exposed; gravity, teleports and
  resets from the component. The asset keeps
  a Chaos config beside NeDO's, so Chaos simulates it wherever NeDO is off (`nedo.Enable 0`, no GPU, a server), and
  NeDO can take density, friction, thickness and gravity from it (`bUseChaosConfig`).
- **NeDO**: the solve. Each substep is an implicit Euler step whose incremental potential (inertia, gravity, StVK
  membrane, dihedral bending, body contact with friction) is minimised by NeDO's pretrained graph network instead of
  Newton or XPBD iterations, which keeps stiff, inextensible fabric stable in few iterations. Chaos' animation
  constraint (Max Distance) and its air drag enter the potential as two more terms the optimizer minimises.
- **Between the two**: Max Distance is also held as Chaos holds it, as a hard limit on each substep's result, so a
  point the network overshoots is brought back before its velocity is taken. Bending rests at the angle the cloth was
  drawn with (Chaos' rest angles), not flat as in NeDO's training garments, so a hem or a fold keeps its shape. A
  triangle crushed to a sliver is left out of the model, and a force that is not a number is dropped, so one bad
  triangle in an imported mesh cannot spread through the cloth. Each cloth is solved around its own middle, so a prop
  far from the world's origin keeps millimetre precision.

**How it runs**

- One factory, chosen per clothing asset: Unreal 5.9 asks each registered clothing simulation in turn whether it takes
  an asset. NeDO puts itself first (again once the engine is up, in case a later module registered) and takes only
  assets with an enabled `UNeDOClothConfig`; the rest go to Chaos. One skeletal mesh can carry cloth of both kinds.
- Every NeDO cloth in the frame is packed into the same GPU buffers and stepped in one render graph:
  predict, then per iteration gradient, gradient scale, encoder, graph block and direction head, step-scale controller,
  apply; then the step's end. The network runs with a group of 96 threads for 8 vertices, one thread per channel, its
  weights read in order (`Extras/checkpoint.py` stores every layer transposed). Gradients are gathered per vertex, so
  no float atomics are needed.
- Results come back to the CPU a frame or two later and are handed to the skeletal mesh relative to the cloth's
  reference bone, as Chaos does, so the cloth stays on the body; only its own motion is that late.
- Cloth rests where it is when no player looks towards it (its bounds outside every player camera's view cone for half
  a second) or it is farther than `SleepDistance`; past `DetailDistance` it takes half the iterations. (The usual
  "recently rendered" test says little: ray tracing and shadows mark nearby moving meshes rendered wherever the camera
  looks.) A slow frame does not make the next one slower: past 1/30 s the cloth runs behind the clock, at most two
  substeps a frame, as Chaos does past its MaxPhysicsDelta.

**Defaults**: two substeps of 1/120 s at 60 fps, 10 iterations each. The pretrained network was trained at 1/300 s with
30 iterations; at 1/120 s with 10 it gives the same stretch and motion (see Verification), a ninth of the work.

## Use

1. Add the plugin to a project (copy `NeDO` into `Plugins`, or point `AdditionalPluginDirectories` at this folder).
2. Make clothing data on a skeletal mesh as usual and paint its Max Distance, then add a `NeDO Cloth Config` to the
   clothing asset's configs. In C++, `NeDOCloth::Make` (module NeDOEditor) does all of this for a section, binding
   it as the Skeletal Mesh Editor does; with `MaxVertices` it first simplifies the section (GeometryProcessing's
   quadric edge collapse, open edges kept), as the solver's cost follows the vertices; `MinEdgeLength` then collapses
   the millimetre edges a model's hems leave, which make a cloth too stiff for few iterations. `Thickness` welds a
   panel modelled with two faces (a towel's terry, a drape) into the one sheet a cloth solver needs; a crushed tube (a
   cord, a strap) is recognised and kept as it is. `NeDOCloth::MakeBodies` makes
   the physics asset of boxes, spheres and capsules a cloth rests on.
3. Console: `nedo.Enable 0|1` (taken as cloth is recreated), `nedo.Iterations N` (overrides every cloth), `nedo.Log 1`
   (cloths, awake vertices, substeps), `nedo.Stats 1` (how far each cloth hangs from its rest pose, and how far its
   normals turn), `nedo.WindScale X` (all wind, on top of each asset's), `nedo.Awake 1` (every cloth simulates,
   seen or not: for measuring).
4. A clothing asset NeDO should leave to Chaos keeps its NeDO config with `bEnabled` off: a towel folded over a rail,
   two layers of one sheet a hand apart, is such a case, as the network was trained on single layers that hang free.

## Verification

- `Extras/truth.py` runs NeDO's own CUDA solver (in the `unreal-nedo/cuda` container: `docker build -t unreal-nedo/cuda:1 Extras`)
  on a towel hanging from a moving line. `Extras/reference.py` is the same solver in NumPy.
- `nedo.Test [dt] [iterations] [seconds]` runs that towel on the plugin's GPU solver and logs the same line:

| t | NeDO's CUDA solver: lowest y (m), max stretch, mean stretch | the plugin on D3D12 |
|---|---|---|
| 0.01 s | −0.801, 1.051, 1.000 | −0.801, 1.051, 1.000 |
| 0.11 s | −0.859, 1.214, 1.014 | −0.860, 1.212, 1.014 |
| 0.41 s | −0.866, 1.255, 1.015 | −0.871, 1.267, 1.016 |
| 0.81 s | −0.830, 1.263, 1.009 | −0.835, 1.269, 1.010 |
| 1.11 s | −0.830, 1.326, 1.014 | −0.824, 1.329, 1.014 |
| 2.00 s | −0.784, 1.329, 1.008 | −0.776, 1.338, 1.008 |

(Towel 0.5 × 0.8 m, 240 vertices, top row swept 0.25·sin 4t m; 1/120 s, 10 iterations. Both: `truth.py <pt> 0.0083333 10 2`
and `nedo.Test 0.0083333 10 2`, run with no other NeDO cloth in the scene (`nedo.Enable 0`), as the solver steps all cloth together at
the frame's pace. They part slowly as float rounding differs, as two runs of a chaotic system do.)

**Cost** (GeForce RTX 4080, D3D12, 10 iterations): `nedo.Test 0.0083333 10 3 100`, a hundred towels (24,000 vertices) in one
substep, takes 4.5 ms. In Afterlight's swimming hall, 91 panels (7,536 vertices) with the whole hall in view take
3.0 ms for two substeps; looking at one corner, under 1 ms.

## Not (yet) carried over from NeDO

Cloth-cloth contact and DAT's collision-safe truncation: each update is limited to the radius DAT allows in free space
instead. Volumetric (tetrahedral) bodies and stitches.

## Licence

NeDO and its pretrained checkpoint are under the Apache License 2.0 (`NeDO/LICENSE-NeDO.txt`); the weights compiled
into the plugin (`NeDOWeights.inl`) are that checkpoint, transposed. The checkpoint was trained on garments from HOOD
and ContourCraft and motions from the VTO dataset with SMPL bodies; check their terms for your use.
