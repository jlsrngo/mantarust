//! Port of upstream source/conjugategrad.h + conjugategrad.cpp.
//! Deviations: GridCg owns its grids (upstream holds references/pointers;
//! use into_dst() to recover the solution grid). The APPLYMAT template
//! becomes an enum (ApplyMatrix / ApplyMatrix2D). PC_MGP depends on
//! GridMg from multigrid.h (roadmap step 11, not yet ported) — here it is
//! the MgPrecondition trait; step 11 will provide the concrete GridMg.
//! Flat neighbor reads that would leave the allocation upstream (UB)
//! read 0.0 here instead. CG_DEBUG upstream is a compile-time false.

use crate::commonkernels::{grid_sum_sqr, invert_check_fluid};
use crate::general::{square, Error, IndexInt};
use crate::grid::{FlagGrid, RealGrid, VecGrid};
use crate::kernel;
use crate::vectorbase::{Real, Vec3i, VECTOR_EPSILON};

pub const CG_DEBUG: bool = false;
pub const CG_DEBUGLEVEL: i32 = 3;

/// Upstream GridCgInterface::PreconditionType.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum PreconditionType { PCNone = 0, PCICP = 1, PCMICP = 2, PCMGP = 3 }

/// Multigrid preconditioner interface (upstream GridMg surface used by CG;
/// concrete type arrives with the multigrid port, roadmap step 11).
pub trait MgPrecondition {
    fn is_a_set(&self) -> bool;
    fn set_a(&mut self, a0: &mut RealGrid, ai: &mut RealGrid, aj: &mut RealGrid, ak: &mut RealGrid);
    fn set_coarsest_level_accuracy(&mut self, acc: Real);
    fn set_smoothing(&mut self, pre: i32, post: i32);
    /// Upstream ApplyPreconditionMultigrid body: setRhs(var1); doVCycle(dst).
    fn apply_cycle(&mut self, dst: &mut RealGrid, var1: &RealGrid);
}

fn flat(g: &RealGrid, idx: i64) -> Real {
    if idx >= 0 && (idx as usize) < g.len() { g.data()[idx as usize] } else { 0.0 }
}
fn idx3(g: &RealGrid, i: i32, j: i32, k: i32) -> IndexInt { g.base().index(i, j, k) }
fn strd(g: &RealGrid) -> (i64, i64, i64) { (g.get_stride_x(), g.get_stride_y(), g.get_stride_z()) }

/// Upstream ApplyMatrix kernel (symmetric stored matrix, 3D).
pub fn apply_matrix(flags: &FlagGrid, dst: &mut RealGrid, src: &RealGrid, a0: &RealGrid, ai: &RealGrid, aj: &RealGrid, ak: &RealGrid) {
    let (x, y, z) = strd(src);
    for idx in 0..src.len() as IndexInt {
        if !flags.is_fluid_idx(idx) { dst.data_mut()[idx as usize] = src.data()[idx as usize]; continue; }
        let s = |o: i64| flat(src, idx + o);
        dst.data_mut()[idx as usize] = s(0) * flat(a0, idx)
            + s(-x) * flat(ai, idx - x) + s(x) * flat(ai, idx)
            + s(-y) * flat(aj, idx - y) + s(y) * flat(aj, idx)
            + s(-z) * flat(ak, idx - z) + s(z) * flat(ak, idx);
    }
}
/// Upstream ApplyMatrix2D kernel (Ak unused).
pub fn apply_matrix_2d(flags: &FlagGrid, dst: &mut RealGrid, src: &RealGrid, a0: &RealGrid, ai: &RealGrid, aj: &RealGrid) {
    let (x, y, _) = strd(src);
    for idx in 0..src.len() as IndexInt {
        if !flags.is_fluid_idx(idx) { dst.data_mut()[idx as usize] = src.data()[idx as usize]; continue; }
        let s = |o: i64| flat(src, idx + o);
        dst.data_mut()[idx as usize] = s(0) * flat(a0, idx)
            + s(-x) * flat(ai, idx - x) + s(x) * flat(ai, idx)
            + s(-y) * flat(aj, idx - y) + s(y) * flat(aj, idx);
    }
}

/// Upstream MakeLaplaceMatrix kernel (bnd=1; grids assumed zeroed by caller).
pub fn make_laplace_matrix(flags: &FlagGrid, a0: &mut RealGrid, ai: &mut RealGrid, aj: &mut RealGrid, ak: &mut RealGrid, fractions: Option<&VecGrid>) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if !flags.is_fluid(i, j, k) { continue; }
        match fractions {
            None => {
                if !flags.is_obstacle(i - 1, j, k) { *a0.get_mut(i, j, k) += 1.0; }
                if !flags.is_obstacle(i + 1, j, k) { *a0.get_mut(i, j, k) += 1.0; }
                if !flags.is_obstacle(i, j - 1, k) { *a0.get_mut(i, j, k) += 1.0; }
                if !flags.is_obstacle(i, j + 1, k) { *a0.get_mut(i, j, k) += 1.0; }
                if is3 && !flags.is_obstacle(i, j, k - 1) { *a0.get_mut(i, j, k) += 1.0; }
                if is3 && !flags.is_obstacle(i, j, k + 1) { *a0.get_mut(i, j, k) += 1.0; }
                if flags.is_fluid(i + 1, j, k) { ai.set(i, j, k, -1.0); }
                if flags.is_fluid(i, j + 1, k) { aj.set(i, j, k, -1.0); }
                if is3 && flags.is_fluid(i, j, k + 1) { ak.set(i, j, k, -1.0); }
            }
            Some(fr) => {
                *a0.get_mut(i, j, k) += fr.get(i, j, k).x;
                *a0.get_mut(i, j, k) += fr.get(i + 1, j, k).x;
                *a0.get_mut(i, j, k) += fr.get(i, j, k).y;
                *a0.get_mut(i, j, k) += fr.get(i, j + 1, k).y;
                if is3 { *a0.get_mut(i, j, k) += fr.get(i, j, k).z; }
                if is3 { *a0.get_mut(i, j, k) += fr.get(i, j, k + 1).z; }
                if flags.is_fluid(i + 1, j, k) { ai.set(i, j, k, -fr.get(i + 1, j, k).x); }
                if flags.is_fluid(i, j + 1, k) { aj.set(i, j, k, -fr.get(i, j + 1, k).y); }
                if is3 && flags.is_fluid(i, j, k + 1) { ak.set(i, j, k, -fr.get(i, j, k + 1).z); }
            }
        }
    }
}

/// Upstream InitPreconditionIncompCholesky.
pub fn init_precondition_incomp_cholesky(flags: &FlagGrid, a0: &mut RealGrid, ai: &mut RealGrid, aj: &mut RealGrid, ak: &mut RealGrid,
                                         org_a0: &RealGrid, org_ai: &RealGrid, org_aj: &RealGrid, org_ak: &RealGrid) {
    a0.copy_from(org_a0, true).unwrap();
    ai.copy_from(org_ai, true).unwrap();
    aj.copy_from(org_aj, true).unwrap();
    ak.copy_from(org_ak, true).unwrap();
    let (sx, sy, sz, is3) = (a0.get_size_x(), a0.get_size_y(), a0.get_size_z(), a0.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if flags.is_fluid(i, j, k) {
            let idx = idx3(a0, i, j, k) as usize;
            a0.data_mut()[idx] = a0.data()[idx].sqrt();
            let inv_diagonal = 1.0 / a0.data()[idx];
            ai.data_mut()[idx] *= inv_diagonal;
            aj.data_mut()[idx] *= inv_diagonal;
            ak.data_mut()[idx] *= inv_diagonal;
            let (ai_v, aj_v, ak_v) = (ai.data()[idx], aj.data()[idx], ak.data()[idx]);
            if a0.is_in_bounds(Vec3i::new(i + 1, j, k)) { *a0.get_mut(i + 1, j, k) -= square(ai_v); }
            if a0.is_in_bounds(Vec3i::new(i, j + 1, k)) { *a0.get_mut(i, j + 1, k) -= square(aj_v); }
            if a0.is_in_bounds(Vec3i::new(i, j, k + 1)) { *a0.get_mut(i, j, k + 1) -= square(ak_v); }
        }
    }
    invert_check_fluid(flags, a0);
}

/// Upstream InitPreconditionModifiedIncompCholesky2 (Bridson mICP).
pub fn init_precondition_modified_incomp_cholesky2(flags: &FlagGrid, aprec: &mut RealGrid, a0: &RealGrid, ai: &RealGrid, aj: &RealGrid, ak: &RealGrid) {
    aprec.clear();
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    let (x, y, z) = strd(a0);
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_fluid(i, j, k) { continue; }
        let idx = idx3(a0, i, j, k);
        let (tau, sigma) = (0.97f32, 0.25f32);
        let g = |gr: &RealGrid, off: i64| flat(gr, idx + off);
        let (aim, ajm, akm) = (g(ai, -x), g(aj, -y), g(ak, -z));
        let (pim, pjm, pkm) = (g(aprec, -x), g(aprec, -y), g(aprec, -z));
        let mut e = g(a0, 0) - square(aim * pim) - square(ajm * pjm) - square(akm * pkm);
        e -= tau * (aim * (g(aj, -x) + g(ak, -x)) * square(pim)
            + ajm * (g(ai, -y) + g(ak, -y)) * square(pjm)
            + akm * (g(ai, -z) + g(aj, -z)) * square(pkm));
        if e < sigma * g(a0, 0) { e = g(a0, 0); }
        aprec.data_mut()[idx as usize] = 1.0 / e.sqrt();
    }
}

/// Upstream InitPreconditionMultigrid body (trait = GridMg surface).
pub fn init_precondition_multigrid(mg: &mut dyn MgPrecondition, a0: &mut RealGrid, ai: &mut RealGrid, aj: &mut RealGrid, ak: &mut RealGrid, acc: Real) {
    if !mg.is_a_set() { mg.set_a(a0, ai, aj, ak); }
    mg.set_coarsest_level_accuracy(acc * 1e-4);
    mg.set_smoothing(1, 1);
}

/// Upstream ApplyPreconditionIncompCholesky (forward + backward substitution).
pub fn apply_precondition_incomp_cholesky(dst: &mut RealGrid, var1: &RealGrid, flags: &FlagGrid,
                                          a0: &RealGrid, ai: &RealGrid, aj: &RealGrid, ak: &RealGrid) {
    let (sx, sy, sz, is3) = (dst.get_size_x(), dst.get_size_y(), dst.get_size_z(), dst.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_fluid(i, j, k) { continue; }
        let v = a0.get(i, j, k) * (var1.get(i, j, k)
            - dst.get(i - 1, j, k) * ai.get(i - 1, j, k)
            - dst.get(i, j - 1, k) * aj.get(i, j - 1, k)
            - dst.get(i, j, k - 1) * ak.get(i, j, k - 1));
        dst.set(i, j, k, v);
    }
    for (i, j, k) in kernel::for_ijk_reverse(sx, sy, sz) {
        if !flags.is_fluid(i, j, k) { continue; }
        let cur = dst.get(i, j, k);
        let v = a0.get(i, j, k) * (cur
            - dst.get(i + 1, j, k) * ai.get(i, j, k)
            - dst.get(i, j + 1, k) * aj.get(i, j, k)
            - dst.get(i, j, k + 1) * ak.get(i, j, k));
        dst.set(i, j, k, v);
    }
}

/// Upstream ApplyPreconditionModifiedIncompCholesky2.
pub fn apply_precondition_modified_incomp_cholesky2(dst: &mut RealGrid, var1: &RealGrid, flags: &FlagGrid,
                                                    aprec: &RealGrid, ai: &RealGrid, aj: &RealGrid, ak: &RealGrid) {
    let (sx, sy, sz, is3) = (dst.get_size_x(), dst.get_size_y(), dst.get_size_z(), dst.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_fluid(i, j, k) { continue; }
        let p = *aprec.get(i, j, k);
        let v = p * (var1.get(i, j, k)
            - dst.get(i - 1, j, k) * ai.get(i - 1, j, k) * aprec.get(i - 1, j, k)
            - dst.get(i, j - 1, k) * aj.get(i, j - 1, k) * aprec.get(i, j - 1, k)
            - dst.get(i, j, k - 1) * ak.get(i, j, k - 1) * aprec.get(i, j, k - 1));
        dst.set(i, j, k, v);
    }
    for (i, j, k) in kernel::for_ijk_reverse(sx, sy, sz) {
        if !flags.is_fluid(i, j, k) { continue; }
        let p = *aprec.get(i, j, k);
        let cur = *dst.get(i, j, k);
        let v = p * (cur
            - dst.get(i + 1, j, k) * ai.get(i, j, k) * p
            - dst.get(i, j + 1, k) * aj.get(i, j, k) * p
            - dst.get(i, j, k + 1) * ak.get(i, j, k) * p);
        dst.set(i, j, k, v);
    }
}

/// Upstream GridDotProduct (f64 accumulation).
pub fn grid_dot_product(a: &RealGrid, b: &RealGrid) -> f64 {
    a.data().iter().zip(b.data().iter()).map(|(x, y)| (*x as f64) * (*y as f64)).sum()
}

/// Upstream InitSigma kernel (residual = rhs - temp; fluid-only sigma).
pub fn init_sigma(flags: &FlagGrid, dst: &mut RealGrid, rhs: &RealGrid, temp: &RealGrid) -> f64 {
    let mut sigma = 0f64;
    for idx in 0..dst.len() {
        let res = rhs.data()[idx] as f64 - temp.data()[idx] as f64;
        dst.data_mut()[idx] = res as Real;
        if flags.is_fluid_idx(idx as IndexInt) { sigma += res * res; }
    }
    sigma
}

/// Upstream UpdateSearchVec kernel.
pub fn update_search_vec(dst: &mut RealGrid, src: &RealGrid, factor: Real) {
    for idx in 0..dst.len() { dst.data_mut()[idx] = src.data()[idx] + factor * dst.data()[idx]; }
}

fn grid_scaled_add(dst: &mut RealGrid, src: &RealGrid, factor: Real) {
    for idx in 0..dst.len() { dst.data_mut()[idx] += src.data()[idx] * factor; }
}

/// Upstream template argument: which ApplyMatrix kernel to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApplyMat { Matrix3D, Matrix2D }

/// Upstream template<class APPLYMAT> class GridCg (owned grids, see module doc).
pub struct GridCg {
    dst: RealGrid,
    rhs: RealGrid,
    residual: RealGrid,
    search: RealGrid,
    flags: FlagGrid,
    tmp: RealGrid,
    a0: RealGrid,
    ai: RealGrid,
    aj: RealGrid,
    ak: RealGrid,
    pc_a0: Option<RealGrid>,
    pc_ai: Option<RealGrid>,
    pc_aj: Option<RealGrid>,
    pc_ak: Option<RealGrid>,
    mg: Option<Box<dyn MgPrecondition>>,
    pc_method: PreconditionType,
    apply_mat: ApplyMat,
    inited: bool,
    iterations: i32,
    sigma: Real,
    accuracy: Real,
    res_norm: Real,
    use_l2_norm: bool,
}
impl GridCg {
    pub fn new(dst: RealGrid, rhs: RealGrid, residual: RealGrid, search: RealGrid, flags: FlagGrid, tmp: RealGrid,
               a0: RealGrid, ai: RealGrid, aj: RealGrid, ak: RealGrid, apply_mat: ApplyMat) -> Self {
        Self {
            dst, rhs, residual, search, flags, tmp, a0, ai, aj, ak,
            pc_a0: None, pc_ai: None, pc_aj: None, pc_ak: None, mg: None,
            pc_method: PreconditionType::PCNone, apply_mat,
            inited: false, iterations: 0, sigma: 0.0, accuracy: VECTOR_EPSILON, res_norm: 1e20,
            use_l2_norm: true,
        }
    }
    pub fn force_reinit(&mut self) { self.inited = false; }
    pub fn set_use_l2_norm(&mut self, set: bool) { self.use_l2_norm = set; }
    pub fn get_sigma(&self) -> Real { self.sigma }
    pub fn get_iterations(&self) -> Real { self.iterations as Real }
    pub fn get_res_norm(&self) -> Real { self.res_norm }
    pub fn set_accuracy(&mut self, set: Real) { self.accuracy = set; }
    pub fn get_accuracy(&self) -> Real { self.accuracy }
    pub fn dst(&self) -> &RealGrid { &self.dst }
    pub fn into_dst(self) -> RealGrid { self.dst }
    pub fn take_mg(&mut self) -> Option<Box<dyn MgPrecondition>> { self.mg.take() }
    pub fn set_rhs(&mut self, rhs: &RealGrid) { self.rhs.copy_from(rhs, true).unwrap(); }

    /// Upstream setICPreconditioner (2D: warning once, preconditioner disabled).
    pub fn set_ic_preconditioner(&mut self, method: PreconditionType, a0: RealGrid, ai: RealGrid, aj: RealGrid, ak: RealGrid) -> Result<(), Error> {
        if method != PreconditionType::PCICP && method != PreconditionType::PCMICP {
            return Err(Error::new("GridCg::setICPreconditioner: Invalid method specified."));
        }
        self.pc_method = method;
        static PRINTED: std::sync::Once = std::sync::Once::new();
        if !a0.is_3d() {
            PRINTED.call_once(|| crate::deb_msg!(1, "ICP/mICP pre-conditioning only supported in 3D for now, disabling it."));
            self.pc_method = PreconditionType::PCNone;
        }
        self.pc_a0 = Some(a0); self.pc_ai = Some(ai); self.pc_aj = Some(aj); self.pc_ak = Some(ak);
        Ok(())
    }
    /// Upstream setMGPreconditioner.
    pub fn set_mg_preconditioner(&mut self, method: PreconditionType, mg: Box<dyn MgPrecondition>) -> Result<(), Error> {
        if method != PreconditionType::PCMGP {
            return Err(Error::new("GridCg::setMGPreconditioner: Invalid method specified."));
        }
        self.pc_method = method;
        self.mg = Some(mg);
        Ok(())
    }

    fn apply_precondition(&mut self) {
        match self.pc_method {
            PreconditionType::PCICP => {
                let residual = self.residual.clone();
                let flags = self.flags.clone();
                let (pa0, pai, paj, pak) = (
                    self.pc_a0.as_ref().unwrap().clone(), self.pc_ai.as_ref().unwrap().clone(),
                    self.pc_aj.as_ref().unwrap().clone(), self.pc_ak.as_ref().unwrap().clone());
                apply_precondition_incomp_cholesky(&mut self.tmp, &residual, &flags, &pa0, &pai, &paj, &pak);
            }
            PreconditionType::PCMICP => {
                let residual = self.residual.clone();
                let flags = self.flags.clone();
                let pa0 = self.pc_a0.as_ref().unwrap().clone();
                let (ai, aj, ak) = (self.ai.clone(), self.aj.clone(), self.ak.clone());
                apply_precondition_modified_incomp_cholesky2(&mut self.tmp, &residual, &flags, &pa0, &ai, &aj, &ak);
            }
            PreconditionType::PCMGP => {
                let res = self.residual.clone();
                self.mg.as_mut().unwrap().apply_cycle(&mut self.tmp, &res);
            }
            PreconditionType::PCNone => { let r = self.residual.clone(); self.tmp.copy_from(&r, true).unwrap(); }
        }
    }

    /// Upstream doInit().
    pub fn do_init(&mut self) {
        self.inited = true;
        self.iterations = 0;
        self.dst.clear();
        let rhs = self.rhs.clone();
        self.residual.copy_from(&rhs, true).unwrap();
        match self.pc_method {
            PreconditionType::PCICP => {
                assert!(self.dst.is_3d(), "ICP only supports 3D grids so far");
                let (oa0, oai, oaj, oak) = (self.a0.clone(), self.ai.clone(), self.aj.clone(), self.ak.clone());
                let flags = self.flags.clone();
                init_precondition_incomp_cholesky(&flags,
                    self.pc_a0.as_mut().unwrap(), self.pc_ai.as_mut().unwrap(), self.pc_aj.as_mut().unwrap(), self.pc_ak.as_mut().unwrap(),
                    &oa0, &oai, &oaj, &oak);
                self.apply_precondition();
            }
            PreconditionType::PCMICP => {
                assert!(self.dst.is_3d(), "mICP only supports 3D grids so far");
                let (a0, ai, aj, ak) = (self.a0.clone(), self.ai.clone(), self.aj.clone(), self.ak.clone());
                let flags = self.flags.clone();
                init_precondition_modified_incomp_cholesky2(&flags, self.pc_a0.as_mut().unwrap(), &a0, &ai, &aj, &ak);
                self.apply_precondition();
            }
            PreconditionType::PCMGP => {
                let acc = self.accuracy;
                let (a0, ai, aj, ak) = (&mut self.a0, &mut self.ai, &mut self.aj, &mut self.ak);
                init_precondition_multigrid(self.mg.as_mut().unwrap().as_mut(), a0, ai, aj, ak, acc);
                self.apply_precondition();
            }
            PreconditionType::PCNone => { let r = self.residual.clone(); self.tmp.copy_from(&r, true).unwrap(); }
        }
        let tmp = self.tmp.clone();
        self.search.copy_from(&tmp, true).unwrap();
        self.sigma = grid_dot_product(&self.tmp, &self.residual.clone()) as Real;
    }

    /// Upstream iterate(): Err mirrors errMsg divergence throw.
    pub fn iterate(&mut self) -> Result<bool, Error> {
        if !self.inited { self.do_init(); }
        self.iterations += 1;
        let flags = self.flags.clone();
        let search = self.search.clone();
        match self.apply_mat {
            ApplyMat::Matrix3D => apply_matrix(&flags, &mut self.tmp, &search, &self.a0.clone(), &self.ai.clone(), &self.aj.clone(), &self.ak.clone()),
            ApplyMat::Matrix2D => apply_matrix_2d(&flags, &mut self.tmp, &search, &self.a0.clone(), &self.ai.clone(), &self.aj.clone()),
        }
        let dp = grid_dot_product(&self.tmp.clone(), &search);
        let alpha = if dp.abs() > 0.0 { (self.sigma as f64 / dp) as Real } else { 0.0 };
        grid_scaled_add(&mut self.dst, &search, alpha);
        let tmp = self.tmp.clone();
        grid_scaled_add(&mut self.residual, &tmp, -alpha);
        self.apply_precondition();
        self.res_norm = if self.use_l2_norm { grid_sum_sqr(&self.residual) as Real } else { self.residual.get_max_abs() };
        if self.res_norm < self.accuracy {
            self.sigma = self.res_norm;
            return Ok(false);
        }
        let sigma_new = grid_dot_product(&self.tmp.clone(), &self.residual.clone()) as Real;
        let beta = sigma_new / self.sigma;
        let tmp2 = self.tmp.clone();
        update_search_vec(&mut self.search, &tmp2, beta);
        crate::deb_msg!(CG_DEBUGLEVEL, "GridCg::iterate i={} sigmaNew={} sigmaLast={} alpha={} beta={} ", self.iterations, sigma_new, self.sigma, alpha, beta);
        self.sigma = sigma_new;
        if !(self.res_norm < 1e35) {
            return Err(Error::new("GridCg::iterate: The CG solver diverged, residual norm > 1e30, stopping."));
        }
        Ok(true)
    }

    /// Upstream solve(maxIter).
    pub fn solve(&mut self, max_iter: i32) -> Result<(), Error> {
        for _ in 0..max_iter {
            if !self.iterate()? { break; }
        }
        Ok(())
    }
}

fn diffusion_setup(flags: &FlagGrid, alpha: Real) -> (RealGrid, RealGrid, RealGrid, RealGrid) {
    let size = flags.get_size();
    let mk = || RealGrid::new(size, flags.is_3d());
    let (mut a0, mut ai, mut aj, mut ak) = (mk(), mk(), mk(), mk());
    let mut dummy = FlagGrid::flag_new(size, flags.is_3d());
    dummy.set_const(crate::grid::cell_type::TYPE_FLUID);
    make_laplace_matrix(&dummy, &mut a0, &mut ai, &mut aj, &mut ak, None);
    for (i, j, k) in kernel::for_ijk(size.x, size.y, size.z, flags.is_3d()) {
        if flags.is_obstacle(i, j, k) {
            ai.set(i, j, k, 0.0); aj.set(i, j, k, 0.0); ak.set(i, j, k, 0.0);
            a0.set(i, j, k, 1.0);
        } else {
            let id = idx3(&a0, i, j, k) as usize;
            ai.data_mut()[id] *= alpha;
            aj.data_mut()[id] *= alpha;
            ak.data_mut()[id] *= alpha;
            a0.data_mut()[id] = a0.data()[id] * alpha + 1.0;
        }
    }
    (a0, ai, aj, ak)
}
fn diffusion_max_iter(flags: &FlagGrid, fac: Real) -> i32 {
    (fac * flags.get_size().max() as Real) as i32 * if flags.is_3d() { 1 } else { 4 }
}
fn zero_like(g: &RealGrid) -> RealGrid { RealGrid::new(g.get_size(), g.is_3d()) }

/// Upstream cgSolveDiffusion for a Real grid (alpha=0.25, fac=1.0, acc=1e-4 defaults upstream).
pub fn cg_solve_diffusion_real(flags: &FlagGrid, u: &mut RealGrid, alpha: Real, cg_max_iter_fac: Real, cg_accuracy: Real) -> Result<(), Error> {
    let (a0, ai, aj, ak) = diffusion_setup(flags, alpha);
    let max_iter = diffusion_max_iter(flags, cg_max_iter_fac);
    let rhs = u.clone();
    let mode = if flags.is_3d() { ApplyMat::Matrix3D } else { ApplyMat::Matrix2D };
    let mut cg = GridCg::new(u.clone(), rhs, zero_like(u), zero_like(u), flags.clone(), zero_like(u), a0, ai, aj, ak, mode);
    cg.set_accuracy(cg_accuracy);
    let res = cg.solve(max_iter);
    let (iters, sigma) = (cg.get_iterations(), cg.get_sigma());
    *u = cg.into_dst();
    crate::deb_msg!(CG_DEBUGLEVEL, "FluidSolver::solveDiffusion iterations:{}, res:{}", iters, sigma);
    res
}

/// Upstream cgSolveDiffusion for a Vec3 (or MAC) grid: per-component solves.
pub fn cg_solve_diffusion_vec(flags: &FlagGrid, vec: &mut VecGrid, alpha: Real, cg_max_iter_fac: Real, cg_accuracy: Real) -> Result<(), Error> {
    let (a0, ai, aj, ak) = diffusion_setup(flags, alpha);
    let max_iter = diffusion_max_iter(flags, cg_max_iter_fac);
    let mode = if flags.is_3d() { ApplyMat::Matrix3D } else { ApplyMat::Matrix2D };
    let size = vec.get_size();
    let mut u = RealGrid::new(size, flags.is_3d());
    let mut cg = GridCg::new(u.clone(), u.clone(), zero_like(&u), zero_like(&u), flags.clone(), zero_like(&u), a0, ai, aj, ak, mode);
    cg.set_accuracy(cg_accuracy);
    let ncomp = if flags.is_3d() { 3 } else { 2 };
    for component in 0..ncomp {
        crate::commonkernels::get_component(vec, &mut u, component);
        cg.force_reinit();
        cg.set_rhs(&u);
        cg.solve(max_iter)?;
        u = cg.dst().clone();
        crate::commonkernels::set_component(vec, &u, component);
        if component + 1 < ncomp {
            let mut next = GridCg::new(u.clone(), u.clone(), zero_like(&u), zero_like(&u), flags.clone(), zero_like(&u),
                RealGrid::new(size, flags.is_3d()), RealGrid::new(size, flags.is_3d()), RealGrid::new(size, flags.is_3d()), RealGrid::new(size, flags.is_3d()), mode);
            std::mem::swap(&mut next.a0, &mut cg.a0); std::mem::swap(&mut next.ai, &mut cg.ai);
            std::mem::swap(&mut next.aj, &mut cg.aj); std::mem::swap(&mut next.ak, &mut cg.ak);
            next.set_accuracy(cg_accuracy);
            cg = next;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    struct IdentityMg { set: bool }
    impl MgPrecondition for IdentityMg {
        fn is_a_set(&self) -> bool { self.set }
        fn set_a(&mut self, _a0: &mut RealGrid, _ai: &mut RealGrid, _aj: &mut RealGrid, _ak: &mut RealGrid) { self.set = true; }
        fn set_coarsest_level_accuracy(&mut self, _acc: Real) {}
        fn set_smoothing(&mut self, _pre: i32, _post: i32) {}
        fn apply_cycle(&mut self, dst: &mut RealGrid, var1: &RealGrid) { dst.copy_from(var1, true).unwrap(); }
    }
    fn poisson(n: i32) -> (FlagGrid, RealGrid, RealGrid, RealGrid, RealGrid, RealGrid) {
        // SPD variant: pure Neumann Laplace is singular, so add the
        // identity shift exactly like cgSolveDiffusion's diffusion matrix.
        let size = Vec3i::new(n, n, n);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.init_domain(1, "xXyYzZ", "", "", "", None);
        flags.fill_grid(TYPE_FLUID);
        let mk = || RealGrid::new(size, true);
        let (mut a0, mut ai, mut aj, mut ak) = (mk(), mk(), mk(), mk());
        make_laplace_matrix(&flags, &mut a0, &mut ai, &mut aj, &mut ak, None);
        for idx in 0..a0.len() {
            if flags.is_fluid_idx(idx as crate::general::IndexInt) { a0.data_mut()[idx] += 1.0; }
        }
        let mut rhs = mk();
        for idx in 0..rhs.len() { if flags.is_fluid_idx(idx as crate::general::IndexInt) { rhs.data_mut()[idx] = 1.0; } }
        (flags, rhs, a0, ai, aj, ak)
    }
    #[test] fn laplace_matrix_and_apply() {
        let size = Vec3i::new(5, 5, 5);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let mk = || RealGrid::new(size, true);
        let (mut a0, mut ai, mut aj, mut ak) = (mk(), mk(), mk(), mk());
        make_laplace_matrix(&flags, &mut a0, &mut ai, &mut aj, &mut ak, None);
        assert_eq!(a0[(2, 2, 2)], 6.0);
        assert_eq!(ai[(2, 2, 2)], -1.0);
        let mut src = mk();
        for k in 0..5 { for j in 0..5 { for i in 0..5 { src.set(i, j, k, i as Real); } } }
        let mut dst = mk();
        apply_matrix(&flags, &mut dst, &src, &a0, &ai, &aj, &ak);
        assert!(dst[(2, 2, 2)].abs() < 1e-6, "{}", dst[(2, 2, 2)]);
        let mut dst2 = mk();
        apply_matrix_2d(&flags, &mut dst2, &src, &a0, &ai, &aj);
        assert!((dst2[(2, 2, 2)] - 4.0).abs() < 1e-6); // 6i - 4i = 2i (A0 still counts z)
    }
    #[test] fn cg_poisson_converges() {
        let size = Vec3i::new(7, 7, 7);
        let (flags, rhs, a0, ai, aj, ak) = poisson(7);
        let mut cg = GridCg::new(RealGrid::new(size, true), rhs.clone(), RealGrid::new(size, true), RealGrid::new(size, true), flags.clone(), RealGrid::new(size, true), a0.clone(), ai.clone(), aj.clone(), ak.clone(), ApplyMat::Matrix3D);
        cg.set_accuracy(1e-8);
        cg.solve(300).unwrap();
        let dst = cg.dst().clone();
        let mut sol = RealGrid::new(size, true);
        apply_matrix(&flags, &mut sol, &dst, &a0, &ai, &aj, &ak);
        let mut res = RealGrid::new(size, true);
        for idx in 0..sol.len() { res.data_mut()[idx] = rhs.data()[idx] - sol.data()[idx]; }
        let rn = grid_sum_sqr(&res).sqrt();
        assert!(rn < 1e-2, "residual {rn}, iters {}", cg.get_iterations());
        assert!(dst.get_max() > 0.0);
    }
    #[test] fn cg_micp_and_mg_paths() {
        let (flags, rhs, a0, ai, aj, ak) = poisson(7);
        let size = flags.get_size();
        let mk = || RealGrid::new(size, true);
        let mut cg = GridCg::new(mk(), rhs.clone(), mk(), mk(), flags.clone(), mk(), a0.clone(), ai.clone(), aj.clone(), ak.clone(), ApplyMat::Matrix3D);
        cg.set_ic_preconditioner(PreconditionType::PCMICP, mk(), mk(), mk(), mk()).unwrap();
        cg.set_accuracy(1e-8);
        cg.solve(300).unwrap();
        assert!(cg.get_res_norm() < 1e-6, "res {}", cg.get_res_norm());
        let mut cg2 = GridCg::new(mk(), rhs.clone(), mk(), mk(), flags.clone(), mk(), a0.clone(), ai.clone(), aj.clone(), ak.clone(), ApplyMat::Matrix3D);
        cg2.set_mg_preconditioner(PreconditionType::PCMGP, Box::new(IdentityMg { set: false })).unwrap();
        cg2.set_accuracy(1e-8);
        cg2.solve(300).unwrap();
        assert!(cg2.get_res_norm() < 1e-6, "res {}", cg2.get_res_norm());
        assert!(cg2.set_ic_preconditioner(PreconditionType::PCNone, mk(), mk(), mk(), mk()).is_err());
    }
    #[test] fn diffusion_smoke() {
        let size = Vec3i::new(5, 5, 5);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let mut u = RealGrid::new(size, true);
        u.set(2, 2, 2, 10.0);
        cg_solve_diffusion_real(&flags, &mut u, 0.25, 1.0, 1e-6).unwrap();
        assert!(u[(2, 2, 2)] < 10.0 && u[(2, 2, 2)] > 0.0, "{}", u[(2, 2, 2)]);
        assert!(u.data().iter().all(|v| v.is_finite()));
        let mut v = VecGrid::new(size, true);
        v.set(2, 2, 2, crate::vectorbase::Vec3::new(10.0, 4.0, 0.0));
        cg_solve_diffusion_vec(&flags, &mut v, 0.25, 1.0, 1e-6).unwrap();
        assert!(v[(2, 2, 2)].x < 10.0 && v[(2, 2, 2)].x > 0.0);
        assert!(v[(2, 2, 2)].z.abs() < 1e-6);
    }
    #[test] fn dot_sigma_helpers() {
        let size = Vec3i::new(2, 2, 1);
        let mut a = RealGrid::new(size, false); a.data_mut().clone_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        let mut b = RealGrid::new(size, false); b.data_mut().clone_from_slice(&[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(grid_dot_product(&a, &b), 5.0 + 12.0 + 21.0 + 32.0);
        let mut flags = FlagGrid::flag_new(size, false); flags.set_const(TYPE_FLUID);
        let mut dst = RealGrid::new(size, false);
        let s = init_sigma(&flags, &mut dst, &b, &a);
        assert_eq!(dst.data(), &[4.0, 4.0, 4.0, 4.0][..]);
        assert_eq!(s, 64.0);
        update_search_vec(&mut dst, &a, 0.5);
        assert_eq!(dst.data(), &[3.0, 4.0, 5.0, 6.0][..]);
    }
}