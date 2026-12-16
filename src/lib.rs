//! mantarust — Rust port of [Mantaflow](https://github.com/thunil/mantaflow).
//!
//! Ported incrementally, file by file following the upstream C++ tree
//! (dependency-adjusted order, see README roadmap). Each upstream file
//! becomes one small commit.
//!
//! Upstream reference commit: `494445143507296d16e467160c1889be657f8f74`
//! License: Apache-2.0 (same as upstream), see `LICENSE`.

pub mod commonkernels;
pub mod conjugategrad;
pub mod fastmarch;
pub mod fluidsolver;
pub mod edgecollapse;
pub mod advection;
pub mod apic;
pub mod extforces;
pub mod fire;
pub mod fluidguiding;
pub mod flip;
pub mod general;
pub mod fileio;
pub mod iogrids;
pub mod iomeshes;
pub mod ioparticles;
pub mod fileio_vdb;
pub mod implicitdensityprojection;
pub mod initplugins;
pub mod grid;
pub mod grid4d;
pub mod integrator;
pub mod randomstream;
pub mod solvana;
pub mod interpol;
pub mod kepsilon;
pub mod kernel;
pub mod levelset;
pub mod mcubes;
pub mod mesh;
pub mod meshplugins;
pub mod shapes;
pub mod simpleimage;
pub mod matrixbase;
pub mod movingobs;
pub mod multigrid;
pub mod noisefield;
pub mod particle;
pub mod pressure;
pub mod secondaryparticles;
pub mod surfaceturbulence;
pub mod tfplugins;
pub mod waveletturbulence;
pub mod waves;
pub mod ptsplugins;
pub mod quaternion;
pub mod rcmatrix;
pub mod turbulencepart;
pub mod vortexpart;
pub mod vortexplugins;
pub mod vortexsheet;
pub mod numpyconvert;
pub mod timing;
pub mod vector4d;
pub mod vectorbase;
pub use vector4d::{Vec4, Vec4i, Vector4D};
pub use vectorbase::{Real, Vec3, Vec3i, Vector3D};
