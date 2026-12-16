# mantarust

A headless Rust library for fluid simulation: 2D/3D (and 4D) grid
solvers, particle systems, meshes, level sets, related effects, and
reading/writing all of their data files. The core library is headless
and has no Python binding; GUIs, a viewer, and a Python binding live
in the separate `python_bridge/` crate.

## Repository contents

### `src/` — the library

One file per topic:

#### Core & math

| Module | What it does |
| --- | --- |
| `vectorbase` | 3D vectors (`Vec3`/`Vec3i`): dot, cross, norm, clamp |
| `vector4d` | 4D vectors (`Vec4`/`Vec4i`) |
| `general` | Error type, scalar helpers (clamp, safe divide), time, debug level |
| `kernel` | Iteration patterns over grid cells (1D/2D/3D/4D ranges) |
| `matrixbase`, `rcmatrix` | Dense and sparse matrix types |
| `quaternion` | Quaternion rotations |
| `randomstream` | MT19937 random number generator |
| `integrator` | Point integration with Euler, RK2, RK4 |
| `interpol` | Interpolation of grid/MAC values |
| `solvana` | Solver for overdetermined linear systems |
| `timing` | Simulation timing/clock helpers |

#### Grids & solvers

| Module | What it does |
| --- | --- |
| `grid` | `Grid<Real/int/Vec3>`, MACGrid, FlagGrid and their basic operations |
| `grid4d` | Four-dimensional grids (x, y, z, t) |
| `fluidsolver` | Simulation manager: domain size, `dx`, registered objects |
| `conjugategrad` | Conjugate-gradient solver for Poisson equations |
| `multigrid` | Multigrid preconditioner for the pressure solver |
| `pressure` | Pressure projection making velocities divergence-free |
| `fastmarch` | Fast marching for signed distance fields |
| `levelset` | Level-set surfaces: reinitialization, union/subtract, mesh to SDF |
| `mcubes` | Marching-cubes tables for meshing isosurfaces |
| `commonkernels` | Common grid kernels (boundaries, clamping, ...) |

#### Particles

| Module | What it does |
| --- | --- |
| `particle` | Basic particle system with per-particle data channels (Real/Vec3/int) and status flags (spray, bubble, foam, tracer, deleted) |
| `flip` | FLIP helpers for fluid particles |
| `apic` | APIC (affine particle-in-cell) advection |
| `advection` | Semi-Lagrangian advection for grids |
| `secondaryparticles` | Secondary particles spawned from surfaces |
| `ptsplugins` | Per-particle point operations |
| `turbulencepart` | Turbulence particles |
| `vortexpart` | Vortex particles |

#### Meshes & geometry

| Module | What it does |
| --- | --- |
| `mesh` | Mesh container: nodes, triangles, corners, channels, mesh data |
| `meshplugins` | Mesh operations and cleanup |
| `edgecollapse` | Mesh simplification by edge collapse |
| `shapes` | Basic geometric shapes (box, sphere, ...) |
| `movingobs` | Moving obstacles inside the domain |

#### Effects

| Module | What it does |
| --- | --- |
| `fire` | Fuel burning, diffusion, and flames |
| `waves` | Wave simulation (wave equation) |
| `surfaceturbulence` | Turbulence on fluid surfaces |
| `fluidguiding` | Fluid guiding using Gaussian blur and ADMM |
| `implicitdensityprojection` | Implicit density projection |
| `kepsilon` | k-epsilon turbulence model |
| `extforces` | External forces applied to the fluid |
| `initplugins` | Initial noise, shapes, and level sets |
| `noisefield` | Wavelet noise |
| `waveletturbulence` | Wavelet turbulence on grids |
| `vortexsheet` | Vortex sheets for thin fluid surfaces |
| `vortexplugins` | Plugins for vortex sheets and swirls |

#### Images & array conversion

| Module | What it does |
| --- | --- |
| `simpleimage` | PPM image read/write and projection onto grids |
| `numpyconvert` | Copying between typed arrays and grids/particle data |
| `tfplugins` | Access to feature data buffers as slices |

#### File I/O

| Module | What it does |
| --- | --- |
| `fileio` | Format headers for Uni files (grid/mesh/particles), Uni size reader, gzip helper (zlib backend; output is byte-identical to upstream for the same payload) |
| `iogrids` | Grid save/read: Uni, Raw, Vol, Txt, Numpy (`.npy`/`.npz`), incl. Grid4d Uni/Raw and per-slice reads |
| `iomeshes` | Mesh save/read: Obj/Bobj text and binary, mesh-data Uni |
| `ioparticles` | Particle and particle-data save/read (Uni) |
| `fileio_vdb` | OpenVDB stub: always returns an error; this format is not supported by the core library (the bridge provides it via its `vdb` feature) |

### Other files

| Path | Contents |
| --- | --- |
| `examples/smoke_scene.rs` | Runnable buoyant smoke plume (buoyancy + curl noise + pressure projection), writes Uni/Numpy files (`cargo run --release --example smoke_scene`) |
| `python_bridge/` | Separate PyO3 bridge crate (core library untouched): full binding surface (grid/Grid4d/particle-data/mesh/solver classes, solver factory creation, and plugin functions incl. FLIP/APIC transfers, k-epsilon, shapes, implicit density projection), `Smoke`/`Water` demo classes, Tkinter GUIs (`python_bridge/gui.py`, `python_bridge/water_gui.py`), a general viewer (`python_bridge/viewer.py`), an upstream-style scene facade (`python_bridge/manta_scene.py`) and a headless scene runner (`python_bridge/scene_runner.py`). Optional OpenVDB density read/write (pyrite-vdb) behind `--features vdb`. Tested by `python_bridge/tests/binding_test.py` and `python_bridge/tests/smoke_test.py` |
| `docs/REMAINING.md` | Design decisions, deliberate limitations (no GUI, no Python binding in the core), and work notes |
| `Cargo.toml` | Package definition; the only default dependency is `flate2` (gzip). Optional features: `parallel` (rayon-based parallel advection), `double-precision` (`Real` becomes `f64`; Uni/Vol/mesh/particle disk formats stay `f32` like upstream, Raw follows native precision, Numpy writing is unsupported like upstream), and `vdb` (OpenVDB density grid IO via pyrite-vdb) |
| `LICENSE` | Apache-2.0 license text |

## Build & test

```bash
cargo test                               # default: Real = f32, sequential
cargo test --features double-precision # Real = f64 (on-disk formats stay f32)
cargo test --features parallel         # rayon-parallel advection (same results)
```

Python bridge (produces `python_bridge/mantarust_py.pyd`):

```powershell
cargo build --release --manifest-path python_bridge/Cargo.toml --features vdb,parallel
Copy-Item python_bridge/target/release/mantarust_py.dll python_bridge/mantarust_py.pyd -Force
python python_bridge/tests/binding_test.py
```

Requires a stable Rust toolchain (and Python 3.11+ for the bridge).

## License

Apache-2.0 — see [LICENSE](LICENSE).
