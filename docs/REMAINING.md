# Remaining Work Documentation - Step 19 (fileio, gui, nopython, preprocessor, pwrapper, python)

Status note: this document is the step-19 record. Work done after
step 19 (Python bridge, viewer/GUIs, OpenVDB in the bridge, parallel
and double-precision features) supersedes some dispositions below;
see "Post-step-19 updates" at the end for the current state.

Snapshot: HEAD `76737b7` (after `tfplugins` + `numpyconvert`), `cargo test`: **204 passed**.
Steps 1–18 complete (including all 19 `source/plugin/*` files). This document
details what remains, the port/stub plan per upstream file, and the
completion criteria per topic. **No item in this document may be declared
complete before its behavior tests pass.**

## Working principles (apply to all remaining topics)

Same order as steps 1–18: read the upstream C++ file → port to a small Rust
module → wire into `src/lib.rs` → behavior tests with exact values computed
manually from the upstream formulas (not smoke tests) → full `cargo test`
green → small commit per topic → push. Upstream bugs found while porting are
preserved as-is and documented in the module documentation.

## 19A. `source/fileio/mantaio.h` + `ioutil.cpp` — I/O foundation

Functions: declarations of all save/load operations (Obj/Bobj, grid
Uni/Raw/Vol/Txt/Numpy, 4D grids, particles/pdata/mdata Uni, OpenVDB), the
`getUniFileSize` helper, and `safeGzopen` (upstream uses zlib `gzFile`;
`.uni` files are gzip-compressed).

Rust plan: module `src/fileio.rs` (or a `src/fileio/` folder) containing the
Uni header structs (grid/mesh/particle), a header reader, and a gzip helper.
Open decision: gzip dependency — add the `flate2` crate (closest to zlib
upstream) or write an uncompressed-only path with a clear error for
compressed files. Recommendation: `flate2` plus byte-exact roundtrip tests
for headers and uncompressed payloads, plus a gzip roundtrip.

Completion criteria: header test read from a hand-written fixture (bytes
assembled manually in the test from the upstream layout) and save→load
roundtrip exactly equal (values + sizes + types).

## 19B. `source/fileio/iogrids.cpp` (39 KB) — grid save/load

Upstream formats & functions:

- **Raw**: `writeGridRaw`/`readGridRaw` for `Grid<int>`, `Grid<Real>`, `Grid<Vec3>` — direct binary dump.
- **Uni**: `writeGridUni`/`readGridUni` (header + payload, gzip) for all three types; multi-grid `writeGridsUni`/`readGridsUni` dispatch via `PbClass` (in Rust: small enum `GridFileRef { Real(..), Int(..), Vec3(..) }` or per-type functions — decide during implementation, do not model a PbClass trait object).
- **Vol**: `writeGridVol`/`readGridVol` ( `Real` specialization plus generic int/Vec3).
- **Txt**: `writeGridTxt`/`readGridTxt` (and multi variants `writeGridsTxt`/`readGridsTxt`).
- **Numpy**: `writeGridNumpy`/`readGridNumpy` (.npy) — reuse the slice layout in `src/numpyconvert.rs`.
- **Grid4d**: `writeGrid4dUni`/`readGrid4dUni` (including `readTslice`/`slice`/`fileHandle` + `readGrid4dUniCleanup`), `writeGrid4dRaw`/`readGrid4dRaw` for int/Real/Vec3/Vec4.

Also closes old deferrals: I/O in `src/grid.rs` (step 5) and
`src/grid4d.rs` (step 7). `printGrid` (debug/gui) stays separate — see 19F.

Completion criteria per format: exact-value roundtrip per type
(int/Real/Vec3, 2D & 3D), sizes/dims read correctly via `getUniFileSize`,
malformed files (mismatched dims, short file) produce `Err` (not panic),
and for Uni/4D one hand-written byte fixture reads matching the upstream
layout.

## 19C. `source/fileio/iomeshes.cpp` (14 KB) — mesh save/load

Functions: `writeObjFile`/`readObjFile` (text),
`writeBobjFile`/`readBobjFile` (binary gzip, `UniMeshHeader`),
`writeMdataUni`/`readMdataUni` for `MeshDataImpl<T>`. Important detail:
the special Real↔double mdata conversion
(`mdataConvertWrite<double>`, `mdataReadConvert<double>`) — the on-disk
payload may be double/int even though `Real = f32` in memory; keep this
conversion.

Closes the load/save deferral in `src/mesh.rs` (step 14).

Completion criteria: Obj and Bobj roundtrip on a small mesh
(nodes/triangles/channels/mdata) exactly equal (positions, indices,
flags, mdata values), append mode `readObjFile(append=true)` correct, and
mdata double→Real converted without losing representable values.

## 19D. `source/fileio/ioparticles.cpp` (11 KB) — particle save/load

Functions: `writeParticlesUni`/`readParticlesUni`
(`BasicParticleSystem`, header `UniPartHeader`),
`writePdataUni`/`readPdataUni` for `ParticleDataImpl<T>` (double/int
conversion specializations same as mdata). Closes the save/load deferral
in `src/particle.rs` (step 15).

Completion criteria: roundtrip of positions + flag_status (including
deleted particles/PDELETE and PNEW) and Real/Vec3/int pdata exactly
equal; on-disk double ↔ in-memory f32 conversion verified for exact test
values (including values outside f32 range that must saturate/truncate
following the C++ cast — document the test outcome).

## 19E. `source/fileio/iovdb.cpp` (22 KB) — OpenVDB (documented stub)

`writeObjectsVDB`/`readObjectsVDB` with NONE/ZIP/BLOSC compression flags
and half precision. This is an external C++ dependency (OpenVDB) with no
equivalent counterpart in this Rust core port.

Plan: **documented stub** — module `src/fileio_vdb.rs` with `Result`
functions that always return `Err(Error::new("OpenVDB not supported ..."))`,
a test asserting that error, and a note here. A full port only if the
product decision changes (e.g. an optional OpenVDB crate behind a
feature), which is out of scope for the current core port.

## 19F. `source/gui/*` (Qt/OpenGL) — documented stub

Files: `qtmain`, `mainwindow`, `glwidget`, `painter`, `meshpainter`,
`particlepainter`, `customctrl` (.h/.cpp, ~80 KB total). This is an
interactive Qt Widgets + OpenGL viewer, not part of the headless solver.

Plan: **not ported**. Reason: mantarust is a headless library; there is
no faithful Qt/OpenGL counterpart in the Rust core. Existing
visualization paths: image export via `src/simpleimage.rs`
(PPM/projectImg) and fileio save/load (19B–19D). If a viewer is wanted
later: a separate crate (e.g. egui/wgpu) outside this repo, consuming
the same data.

Consequence: upstream GUI callbacks (`FluidSolver::setGui`, `printGrid`
viewer) remain without counterparts; a debug `printGrid`, if needed,
enters as a text-to-stdout function in the grid module, separate from
this topic.

## 19G. `source/nopython/*` — non-Python stub macros

Small files: `manta.h` (defines `KERNEL(...)`, `PYTHON(...)`, `returns`,
`alias` as no-ops when Python is disabled), `pclass.h/.cpp` (minimal
PbClass). In Rust there is no Python layer at all, so functionally this
is **already represented** (the entire port is "nopython").

Plan: this documentation is enough; if multi-grid fileio (19B) needs
per-type dispatch, create a local enum in the fileio module — do not
imitate PbClass. No new module is required.

## 19H. `source/preprocessor/*` — build-time code generator

Files: `main.cpp`, `tokenize`, `parse`, `merge`, `codegen_kernel`,
`codegen_python`, `code.cpp/h`, `util` (~85 KB total). This tool scans
the `KERNEL(...)`/`PYTHON()` annotations in the C++ sources and
generates kernel dispatch code + Python glue (`pwrapper/registry.cpp`
etc.).

Plan: **not ported as a runtime**. In Rust, kernels are written directly
as functions (the pattern used throughout the port), so codegen is not
needed. Optional in the future: a dev-only audit tool (e.g. `xtask`)
that scans for port-completeness markers — low value, not a completion
requirement.

## 19I. `source/pwrapper/*` — Python binding (Python C-API)

Files: `registry`, `pconvert`, `pclass`, `pvec3`, `numpyWrap`, `pymain`,
`manta.h`, `pythonInclude.h` (~80 KB total). This is the PbClass class
registry and Python↔C++ conversions that make mantaflow Python scripts
runnable.

Current status in the Rust code: `FluidSolver::create()` is a stub
returning `Err` (`src/fluidsolver.rs`, `create_py_object_stub`), and the
Python wrapper for `TimingData` is also deferred (`src/timing.rs`).

Plan: **documented stub kept**. A faithful Python binding needs PyO3
plus a separate crate outside the core; a product decision is required
before doing it. If done later, completion criteria: a Python script
can create a solver, create grids/particles, call one plugin (e.g.
`advectSemiLagrange`), and run one frame — tested from real Python, not
just Rust unit tests.

## 19J. `source/python/defines.py` — script constants

The only file in this folder: constants (`TypeFluid=1`, `TypeObstacle=2`,
`TypeEmpty=4`, `TypeInflow=8`, `TypeOutflow=16`, `TypeStick=64`,
`TypeReserved=256`, integration modes `IntEuler/RK2/RK4`, CG
preconditioners, particle flags spray/bubble/foam/tracer, VDB
compression). All are already represented as Rust constants
(`grid::cell_type::*`, particle constants in `src/particle.rs`,
integrator modes, `PreconditionType`).

Mapping note that must be verified if a Python binding is made:
`defines.py` does not contain `TypeOpen=32` (present in Rust as
`TYPE_OPEN`), and the Python preconditioner names (`PcMIC`,
`PcMGDynamic`, `PcMGStatic`) are not 1:1 with the C++ enum
`PCNone/PCICP/PCMICP/PCMGP` used by plugins (`preconditioner: i32`).
Do not expose both without an explicit mapping table + value tests.

## Old deferrals closed by step 19

| Deferral (previous location) | Location | Closed by |
|---|---|---|
| Grid save/load + `printGrid` | `src/grid.rs` (step 5) | 19B (optional separate text printGrid) |
| Grid4d save/load | `src/grid4d.rs` (step 7) | 19B |
| `Mesh` load/save | `src/mesh.rs` (step 14) | 19C |
| Particles + pdata save/load | `src/particle.rs` (step 15) | 19D |
| `FluidSolver::create()` Python | `src/fluidsolver.rs` (step 12) | 19I (stays a stub) |
| `TimingData` Python wrapper | `src/timing.rs` | 19I (stays a stub) |
| GUI viewer (Qt/OpenGL) | — | 19F (stub/not ported) |

## Suggested small-commit order for step 19

1. `fileio`: `mantaio.h`/`ioutil` foundation (Uni headers + `getUniFileSize` + gzip).
2. `fileio(iogrids)`: Raw, then Txt, then Vol, then Uni, then Numpy, then Grid4d Uni/Raw (one commit per format if large).
3. `fileio(iomeshes)`: Obj, then Bobj+mdata Uni.
4. `fileio(ioparticles)`: particles Uni, then pdata Uni.
5. `fileio(iovdb)`: stub + error test.
6. `gui`: documented stub (small module with docs + constants if needed) or just this document.
7. `nopython`: this document only (no code), one docs commit if needed.
8. `preprocessor`: this document only (no code).
9. `pwrapper`: keep the `create()` stub; only upgrade if the PyO3 decision is taken as a separate project.
10. `python`: constant mapping table in this document; implementation follows the 19I decision.

## Open decisions (decision needed before related implementation)

1. gzip: add the `flate2` dependency (recommended) vs uncompressed-only + error.
2. Multi-grid fileio: local dispatch enum vs per-type functions (recommended enum/per-type functions; do not imitate `PbClass`).
3. OpenVDB: permanent stub vs optional feature backed by an external crate.
4. GUI: no viewer (recommended, headless) vs a separate Rust viewer outside the repo.
5. Python binding: permanent stub vs PyO3 as a separate crate/feature.

## Step 19 status — complete

19A–19E implemented as small commits (full `cargo test` green at every
commit):

| Topic | Rust module | Commit |
|---|---|---|
| 19A foundation (UniHeader etc., getUniFileSize, safeGzopen) | src/fileio.rs | da71c62 |
| 19B Raw/Txt/Vol/Uni/Grid4d/Numpy | src/iogrids.rs | e633487, 729384f, 199d849, 9c8166e, d956dae, b998eac |
| 19C Obj/Bobj/mdata Uni | src/iomeshes.rs | 4f01276 |
| 19D particles PB02/pdata PD01 | src/ioparticles.rs | 14e150d |
| 19E OpenVDB stub | src/fileio_vdb.rs | c6f5da5 |

Upstream behavior preserved as-is (including its bugs):

- Obj: writing transforms positions via (pos - gs*0.5)*dx, reading
  WITHOUT the inverse transform (upstream asymmetry); "vn" normals are
  read and then discarded because upstream copies the Node without
  storing it back. Bobj append = error ("append not yet
  implemented"), same as upstream.
- Unknown IDs in readMdataUni/readPdataUni: upstream silently succeeds
  without reading. The Rust port initially returned Err here; after the
  differential audit below it matches upstream (silent no-op success).
- Grid4d Vec4 uses elementType 2 in Uni (same as Vec3, upstream).
- f64 mdata/pdata cells are stored as f32 on disk. The Rust "as" cast
  rounds to nearest and saturates out-of-f32-range values to +/-inf
  (and tiny values to 0) — verified in saturation tests.

Dispositions 19F–19I:

- 19F GUI: not ported. mantarust remains a headless library; available
  visualization paths: image export via src/simpleimage.rs and
  fileio save/load (19B–19D). A future viewer = a separate crate
  outside this repo.
- 19G nopython: the entire Rust port is nopython. Multi-grid dispatch
  in the fileio modules uses per-type generic functions (local payload
  traits), not a PbClass-style registry enum.
- 19H preprocessor: not ported as a runtime; kernels are written
  directly as Rust functions throughout the port (existing pattern).
- 19I pwrapper: stub kept — FluidSolver::create() returns Err in
  src/fluidsolver.rs and the TimingData Python wrapper stays deferred
  in src/timing.rs. A faithful Python binding needs PyO3 as a separate
  crate/project; out of scope for this core port.

### 19J Constant mapping table defines.py -> Rust

| defines.py | Value | Rust |
|---|---|---|
| TypeFluid / FlagFluid | 1 | grid::cell_type::TYPE_FLUID |
| TypeObstacle / FlagObstacle | 2 | TYPE_OBSTACLE |
| TypeEmpty / FlagEmpty | 4 | TYPE_EMPTY |
| TypeInflow / FlagInflow | 8 | TYPE_INFLOW |
| TypeOutflow / FlagOutflow | 16 | TYPE_OUTFLOW |
| (not in defines.py) | — | TYPE_OPEN = 32 (Rust only) |
| TypeStick / FlagStick | 64 | TYPE_STICK |
| TypeReserved / FlagReserved | 256 | TYPE_RESERVED |
| IntEuler | 0 | integrator::INT_EULER |
| IntRK2 | 1 | INT_RK2 |
| IntRK4 | 2 | INT_RK4 |
| PtypeSpray | 2 | particle::PSPRAY (1<<1) |
| PtypeBubble | 4 | PBUBBLE (1<<2) |
| PtypeFoam | 8 | PFOAM (1<<3) |
| PtypeTracer | 16 | PTRACER (1<<4) |
| Compression_None | 0 | fileio_vdb::COMPRESSION_NONE |
| Compression_Zip | 1 | COMPRESSION_ZIP |
| Compression_Blosc | 2 | COMPRESSION_BLOSC |
| Real = float | — | vectorbase::Real = f32 |

Preconditioner warning (must be checked if a Python binding is made):
the numeric values are the same, but the Python names are not 1:1 with
the C++ enum used by plugins (field preconditioner: i32, Rust enum
PreconditionType in src/conjugategrad.rs uses the C++ names):

| defines.py | Value | C++ enum at the same value |
|---|---|---|
| PcNone | 0 | PCNone |
| PcMIC | 1 | PCICP (not PCMICP!) |
| PcMGDynamic | 2 | PCMICP |
| PcMGStatic | 3 | PCMGP |

A Python script passing PcMIC (=1) selects PCICP in C++/Rust. Do not
expose the Pc* names to a Python API without explicitly translating
the values and testing them.

### Open decisions — resolved

1. gzip: CHOSE the flate2 crate (used by all fileio modules).
2. Multi-grid fileio: CHOSE per-type generic functions; PbClass not imitated.
3. OpenVDB: CHOSE permanent stub (19E), until the product decision changes.
4. GUI: CHOSE no viewer in the core (headless).
5. Python binding: CHOSE permanent stub in the core; PyO3 = separate
   project if ever decided.

## Behavior audit vs upstream — success-path alignment

Static per-function audit against upstream, with these fixes:

- DDF2 (readGridUni): now skips the flag bytes (1 byte/element, per
  upstream gzseek) and checks bytesPerElement*elements == cell size.
  The port previously did not skip — a port bug, now covered by a fixture.
- getUniFileSize: missing file / unknown ID produce info "0,0,0"
  (a caller's preset t is preserved and appended when > 0), exactly
  like upstream; a truncated header after a valid ID produces Err
  (upstream assertMsg). The signature now returns Result.
- readGridUni MNT3: bytesPerElement check added; MNT1: exact gridType
  check (not unify), both per upstream asserts.
- Txt: upstream writeGridTxt has a missing-braces bug — return 0
  without braces under if (!ofs.good()), so it always fails without
  writing anything (the file is created empty, then return 0).
  The Rust port replicates this bug exactly; the %g formatter remains
  used by the live Obj path.
- Obj: written values use the same %g format; the reader uses upstream
  operator>> token-stream semantics (arguments may span lines; the
  rest of the last consumed line is discarded).
- getNpzFileSize: the upstream bug (inverted #if guard making it a
  no-op in the default zlib build) is now replicated exactly and
  documented in code; the working .npy/.npz read path remains
  readGridNumpy.
- Added previously missing pieces: quantizeReal/quantizeGrid/
  quantizeGridVec3, printUniFileInfoString, and multi-grid stubs
  (writeGrids*/readGrids*) with verbatim upstream error messages.
- Writer gzip level aligned with upstream mode "wb1"
  (Compression::fast()); safe_gzopen parses the level digit from the
  mode like gzopen.

- Binary readers mimic upstream gzread semantics: a short payload
  partially fills the destination buffer (including a partial final
  cell) with the same assert order (mdata/pdata/particle resize
  happens before the type asserts; Uni/Grid4d have no byte-count
  assert after reading and stay successful; Raw/Vol/mdata/pdata/
  particles assert after the partial fill). Unknown IDs:
  mdata/pdata/particles/Grid4d = silent success without changes;
  3D grids = Err (upstream errMsg). Truncated/corrupt gzip streams
  are reported via gzclose failure after the partial fill.
- Bit-exact mesh normals: the 1/(l0*l2) weights in
  computeVertexNormals are computed in double and cast per component
  (the scalar-templated operator* in vectorbase.h), and normalize
  uses a double reciprocal cast to float (operator*= takes float) —
  verified bit-for-bit against the upstream binary.

Residuals that cannot be byte-identical in principle in this rewrite:

- Uni header info field: the buildInfoString text is replicated
  exactly (including the reference build's version/platform/date
  string, 72 chars + NUL at offset 28); the remaining padding bytes
  of the field are uninitialized stack garbage upstream
  (nondeterministic per run) and zeros in Rust. All readers ignore
  the field beyond the C string. The MD01 dimX/dimY/dimZ fields are
  likewise uninitialized garbage upstream (nondeterministic) and
  ignored by all readers; Rust writes zeros.
- .npz container metadata (cnpy zip directory header vs local writer);
  the .npy payload inside is identical.
- The upstream cnpy .npy writer is corrupt for every type (descr
  '?104', payload written with a 104-byte-per-element stride past the
  data — nondeterministic heap garbage between runs). Files written
  by Rust are correct ('<f4'/'<i4') and readable by both sides; files
  written by C++ are rejected by both readers with the same target
  state. Copying the corrupt writer is meaningless because its own
  output is nondeterministic.
- Remaining error-path representation difference: C++ exception /
  assert message text (with upstream file:line) vs Rust Err messages;
  failure category and final object state match.

Differential verification (done): upstream built (VS2022, Release,
NOPYTHON, float precision) and compared through gen/readall/readbad/info
harnesses on the same small corpus — final result 0 failures:
bit-exact value dumps equal in both directions (C++ writes, Rust
reads, and vice versa), 30 malformed-file cases equal in category and
final state (including partial fills and resize effects), header info
equal, decompressed payloads equal, Obj/Vol/Txt bytes equal.
The differential harness is not part of the repo (it needs the
upstream C++ library built); methodology and results are summarized
here.

## Post-step-19 updates

Everything below supersedes the step-19 dispositions where they
conflict (19E stub decision, 19F viewer, 19I pwrapper, and the
"Real = f32" row of the 19J table). The step-19 sections above remain
as the historical record of the core port.

### Python bridge (separate crate, core untouched)

python_bridge/ (PyO3, built separately from the core):

- Classes: RealGrid/IntGrid/FlagGrid/VecGrid (incl. collocated
  access plus write_uni/read_uni/write_numpy/read_numpy on
  RealGrid), Grid4Real/Grid4Int/Grid4Vec3/Grid4Vec4,
  ParticleSystem with pdata channels (PDataReal/PDataInt/
  PDataVec3), Mesh (Obj/Bobj read/write), FluidSolver with
  factory creation (create_real_grid, create_flag_grid,
  create_vec_grid, create_phi_grid, create_particles,
  create_mesh, create_int_grid), NoiseField, RandomStream,
  and the demo classes Smoke and Water.
- Functions: advection (grid + MAC), pressure solve/correction,
  gravity/buoyancy/force fields, vorticity confinement, noise
  application, wall/open/inflow/outflow boundaries, dissolve, burn
  and flame update, FLIP and APIC transfers, particle euler steps,
  level-set init/reinit and mesh extraction, sphere/box level sets,
  mesh smoothing/subdivision/component cleanup, k-epsilon update,
  implicit density mass mapping, and Uni/Numpy/particle IO.
- Stateful subsystems are intentionally not exposed (fluid guiding,
  surface turbulence, vortex particles); they remain covered by the
  Rust test suite (cargo test, 277 tests). The bridge does not
  expose the Pc* preconditioner names, so the 19J naming caution
  does not apply to it.
- Verified from real Python: python_bridge/tests/binding_test.py,
  smoke_test.py, plus end-to-end scene/GUI runs. The core
  FluidSolver::create stub in src/fluidsolver.rs is unchanged.

### Viewer, GUIs, and scene tooling (all in python_bridge/)

- viewer.py: general Tk viewer attached to a live Smoke/Water
  solver (play/pause/step, orbit camera, PPM snapshot).
- gui.py / water_gui.py: smoke plume and water-drop demos. Their
  run loops were extracted into run_smoke_plume /
  run_water_drop so the full 64/96-frame runs execute headlessly
  in tests (files written, log completed).
- manta_scene.py: upstream-style scene facade composing bridge
  primitives; scene_runner.py: headless smoke/water scene runner
  writing Uni/Numpy/particle files.

### OpenVDB (decision changed for the bridge only)

- Core: src/fileio_vdb.rs gained density-grid read/write
  (write_density_vdb / read_density_vdb) behind the optional core
  feature `vdb` (pyrite-vdb, pure Rust); without the feature they
  return the documented stub error, and the registry-style
  write_objects_vdb/read_objects_vdb remain stubs in all modes.
- Bridge: its `vdb` feature forwards to the core feature and the
  Python functions delegate to the core implementation.
- Verified both directions: files written by the bridge read back
  exactly with the independent vdb-rs reader, and files written by
  the reference C++ OpenVDB library (sphere fog volume and sphere
  level set fixtures) read back with sample values matching their
  published ground truth exactly.

### Optional core features

- parallel: rayon-parallel semi-Lagrangian advection and
  MacCormack correction. The computation is per-cell independent, so
  results are identical to the sequential path; the full test suite
  passes with the feature enabled.
- double-precision: vectorbase::Real becomes f64. Compute code
  uses Real throughout. Disk behavior matches the upstream double
  build exactly (verified against its source): Uni/Vol/mesh/
  particle payloads stay f32 (bytesPerElement=4, as upstream's
  gridConvertWrite does), Raw payloads follow native precision
  (sizeof(T)), and Numpy writing returns upstream's
  "Double precision not yet supported" error. The full test suite
  passes with the feature enabled (numpy-writing tests are gated
  out in this configuration, plus one test asserting the error).
