# mantarust

Rust port of [Mantaflow](https://github.com/thunil/mantaflow)
(upstream `thunil/mantaflow` @ `494445143507296d16e467160c1889be657f8f74`, Apache-2.0).

Ported **incrementally, one small topic per commit**, following the
upstream C++ file order in `source/` (adjusted only where a file depends
on a later one — e.g. `util/vectorbase.h` is included by everything, so
it goes first). The C++ reference clone lives outside this repo
(`D:\\mantaflow-reference` on the dev machine) and is never committed here.

## Roadmap (upstream order)

| # | Upstream C++ | Rust | Status |
|---|--------------|------|--------|
| 1 | `source/util/vectorbase.h/.cpp` | `src/vectorbase.rs` | \u2b1c |
| 2 | `source/general.h/.cpp` | `src/general.rs` | \u2b1c |
| 3 | `source/timing.h/.cpp` | `src/timing.rs` | \u2b1c |
| 4 | `source/kernel.h/.cpp` | `src/kernel.rs` | \u2b1c |
| 5 | `source/grid.h/.cpp` | `src/grid.rs` | \u2b1c |
| 6 | `source/commonkernels.h` | `src/commonkernels.rs` | \u2b1c |
| 7 | `source/grid4d.h/.cpp` | `src/grid4d.rs` | \u2b1c |
| 8 | `source/conjugategrad.h/.cpp` | `src/conjugategrad.rs` | \u2b1c |
| 9 | `source/fastmarch.h/.cpp` | `src/fastmarch.rs` | \u2b1c |
| 10 | `source/levelset.h/.cpp` | `src/levelset.rs` | \u2b1c |
| 11 | `source/multigrid.h/.cpp` | `src/multigrid.rs` | \u2b1c |
| 12 | `source/fluidsolver.h/.cpp` | `src/fluidsolver.rs` | \u2b1c |
| 13 | `source/shapes.h/.cpp` | `src/shapes.rs` | \u2b1c |
| 14 | `source/mesh.h/.cpp`, `edgecollapse.*` | `src/mesh.rs` | \u2b1c |
| 15 | `source/particle.h/.cpp` | `src/particle.rs` | \u2b1c |
| 16 | `turbulencepart.*`, `vortexpart.*`, `vortexsheet.*`, `movingobs.*`, `noisefield.*` | `src/*.rs` | \u2b1c |
| 17 | `source/util/{integrator,interpol,interpolHigh,matrixbase,mcubes,quaternion,randomstream,rcmatrix,solvana,simpleimage,vector4d}.*` | `src/util/*.rs` | \u2b1c |
| 18 | `source/plugin/*` (19 files) | `src/plugin/*.rs` | \u2b1c |
| 19 | `source/fileio/*`, `gui/*`, `nopython/*`, `preprocessor/*`, `pwrapper/*`, `python/*` | later phases | \u2b1c |

## License

Apache-2.0, same as upstream — see `LICENSE` (upstream text).
Original work: Mantaflow team (Tobias Pfaff, Nils Thuerey et al.).
