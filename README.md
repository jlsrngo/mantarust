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
| 1 | `source/util/vectorbase.h/.cpp` | `src/vectorbase.rs` | ✅ |
| 2 | `source/general.h/.cpp` | `src/general.rs` | ✅ |
| 3 | `source/timing.h/.cpp` | `src/timing.rs` | ✅ |
| 4 | `source/kernel.h/.cpp` | `src/kernel.rs` | ✅ |
| 5 | `source/grid.h/.cpp` | `src/grid.rs` | partial (5a-5e; I/O + printGrid deferred) |
| 6 | `source/commonkernels.h` | `src/commonkernels.rs` | ✅ |
| 7 | `source/grid4d.h/.cpp` | `src/grid4d.rs` | ✅ (I/O deferred) |
| 8 | `source/conjugategrad.h/.cpp` | `src/conjugategrad.rs` | ✅ (MG via trait, step 11) |
| 9 | `source/fastmarch.h/.cpp` | `src/fastmarch.rs` | ✅ |
| 10 | `source/levelset.h/.cpp` | `src/levelset.rs` | ✅ |
| 11 | `source/multigrid.h/.cpp` | `src/multigrid.rs` | ✅ |
| 12 | `source/fluidsolver.h/.cpp` | `src/fluidsolver.rs` | ✅ (create() deferred to pwrapper) |
| 13 | `source/shapes.h/.cpp` | `src/shapes.rs` | ✅ (generateMesh/collideMesh at mesh step) |
| 14 | `source/mesh.h/.cpp`, `edgecollapse.*` | `src/mesh.rs` | partial (core + meshSDF + edgecollapse + shape meshes) |
| 15 | `source/particle.h/.cpp` | `src/particle.rs` | ✅ (save/load deferred to fileio) |
| 16 | `turbulencepart.*`, `vortexpart.*`, `vortexsheet.*`, `movingobs.*`, `noisefield.*` | `src/*.rs` | ✅ |
| 17 | `source/util/{integrator,interpol,interpolHigh,matrixbase,mcubes,quaternion,randomstream,rcmatrix,solvana,simpleimage,vector4d}.*` | `src/util/*.rs` | partial (`interpol`, `vector4d`, `mcubes`, `integrator`, `randomstream`, `matrixbase`, `quaternion`, `rcmatrix`, `simpleimage` done, pulled forward) |
| 18 | `source/plugin/*` (19 files) | `src/plugin/*.rs` | ✅ |
| 19 | `source/fileio/*`, `gui/*`, `nopython/*`, `preprocessor/*`, `pwrapper/*`, `python/*` | `src/fileio*.rs` (planned) | ⬜ terdokumentasi — lihat [docs/REMAINING.md](docs/REMAINING.md) |

## Remaining work

Step 19 (file I/O, GUI, nopython, preprocessor, pwrapper, python) is
planned but not yet ported. Per-file plans, stub decisions, and
acceptance criteria are documented in [docs/REMAINING.md](docs/REMAINING.md).
Current state at time of writing: steps 1–18 done, 204 tests passing.

## License

Apache-2.0, same as upstream — see `LICENSE` (upstream text).
Original work: Mantaflow team (Tobias Pfaff, Nils Thuerey et al.).
