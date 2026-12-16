
use crate::conjugategrad::{make_laplace_matrix, ApplyMat, GridCg, MgPrecondition, PreconditionType};
use crate::general::Error;
use crate::grid::{FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::multigrid::GridMg;
use crate::vectorbase::{Real, Vec3, Vec3i};

pub const PC_NONE: i32 = 0;
pub const PC_MIC: i32 = 1;
pub const PC_MG_DYNAMIC: i32 = 2;
pub const PC_MG_STATIC: i32 = 3;

#[derive(Debug, Clone, Copy)]
pub struct PressureOpts {
    pub cg_accuracy: Real,
    pub gf_clamp: Real,
    pub cg_max_iter_fac: Real,
    pub preconditioner: i32,
    pub enforce_compatibility: bool,
    pub use_l2_norm: bool,
    pub zero_pressure_fixing: bool,
    pub surf_tens: Real,
}
impl Default for PressureOpts {
    fn default() -> Self {
        Self { cg_accuracy: 1e-3, gf_clamp: 1e-04, cg_max_iter_fac: 1.5, preconditioner: PC_MIC, enforce_compatibility: false, use_l2_norm: false, zero_pressure_fixing: false, surf_tens: 0.0 }
    }
}

fn theta_helper(inside: Real, outside: Real) -> Real {
    let denom = inside - outside;
    if denom > -1e-04 { return 0.5; }
    (inside / denom).clamp(0.0, 1.0)
}
fn ghost_fluid_helper(idx: i64, offset: i64, phi: &RealGrid, gf_clamp: Real) -> Real {
    let mut alpha = theta_helper(phi.data()[idx as usize], phi.data()[(idx + offset) as usize]);
    if alpha < gf_clamp { alpha = gf_clamp; }
    1.0 - (1.0 / alpha)
}
fn surf_tens_helper(idx: i64, offset: i64, phi: &RealGrid, curv: &RealGrid, surf_tens: Real, gf_clamp: Real) -> Real {
    surf_tens * (curv.data()[(idx + offset) as usize] - ghost_fluid_helper(idx, offset, phi, gf_clamp) * curv.data()[idx as usize])
}
fn ghost_fluid_was_clamped(idx: i64, offset: i64, phi: &RealGrid, gf_clamp: Real) -> bool {
    theta_helper(phi.data()[idx as usize], phi.data()[(idx + offset) as usize]) < gf_clamp
}

pub fn make_rhs(flags: &FlagGrid, rhs: &mut RealGrid, vel: &VecGrid, per_cell_corr: Option<&RealGrid>, fractions: Option<&VecGrid>, obvel: Option<&VecGrid>, phi: Option<&RealGrid>, curv: Option<&RealGrid>, surf_tens: Real, gf_clamp: Real) -> (i32, f64) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    let (mut cnt, mut sum) = (0i32, 0.0f64);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if !flags.is_fluid(i, j, k) {
            rhs.set(i, j, k, 0.0);
            continue;
        }
        let set0;
        match fractions {
            None => {
                let mut s = vel.get(i, j, k).x - vel.get(i + 1, j, k).x + vel.get(i, j, k).y - vel.get(i, j + 1, k).y;
                if vel.is_3d() { s += vel.get(i, j, k).z - vel.get(i, j, k + 1).z; }
                set0 = s;
            }
            Some(fr) => {
                let mut s = fr.get(i, j, k).x * vel.get(i, j, k).x - fr.get(i + 1, j, k).x * vel.get(i + 1, j, k).x
                    + fr.get(i, j, k).y * vel.get(i, j, k).y - fr.get(i, j + 1, k).y * vel.get(i, j + 1, k).y;
                if vel.is_3d() { s += fr.get(i, j, k).z * vel.get(i, j, k).z - fr.get(i, j, k + 1).z * vel.get(i, j, k + 1).z; }
                if let Some(ob) = obvel {
                    s += (1.0 - fr.get(i, j, k).x) * ob.get(i, j, k).x - (1.0 - fr.get(i + 1, j, k).x) * ob.get(i + 1, j, k).x
                        + (1.0 - fr.get(i, j, k).y) * ob.get(i, j, k).y - (1.0 - fr.get(i, j + 1, k).y) * ob.get(i, j + 1, k).y;
                    if ob.is_3d() {
                        s += (1.0 - fr.get(i, j, k).z) * ob.get(i, j, k).z - (1.0 - fr.get(i, j, k + 1).z) * ob.get(i, j, k + 1).z;
                    }
                }
                set0 = s;
            }
        }
        let mut set = set0;
        if let (Some(phi_g), Some(curv_g)) = (phi, curv) {
            let idx = flags.base().index(i, j, k);
            let (x, y, z) = (flags.get_stride_x(), flags.get_stride_y(), flags.get_stride_z());
            if flags.is_empty_cell(i - 1, j, k) { set += surf_tens_helper(idx, -x, phi_g, curv_g, surf_tens, gf_clamp); }
            if flags.is_empty_cell(i + 1, j, k) { set += surf_tens_helper(idx, x, phi_g, curv_g, surf_tens, gf_clamp); }
            if flags.is_empty_cell(i, j - 1, k) { set += surf_tens_helper(idx, -y, phi_g, curv_g, surf_tens, gf_clamp); }
            if flags.is_empty_cell(i, j + 1, k) { set += surf_tens_helper(idx, y, phi_g, curv_g, surf_tens, gf_clamp); }
            if vel.is_3d() {
                if flags.is_empty_cell(i, j, k - 1) { set += surf_tens_helper(idx, -z, phi_g, curv_g, surf_tens, gf_clamp); }
                if flags.is_empty_cell(i, j, k + 1) { set += surf_tens_helper(idx, z, phi_g, curv_g, surf_tens, gf_clamp); }
            }
        }
        if let Some(corr) = per_cell_corr { set += corr.get(i, j, k); }
        sum += set as f64;
        cnt += 1;
        rhs.set(i, j, k, set);
    }
    (cnt, sum)
}

pub fn kn_correct_velocity(flags: &FlagGrid, vel: &mut VecGrid, pressure: &RealGrid) {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
        vel.data_mut().par_iter_mut().enumerate().for_each(|(flat, cell)| {
            let idx = flat as i32;
            let i = idx % sx;
            let rem = idx / sx;
            let j = rem % sy;
            let k = rem / sy;
            if i < 1 || i >= sx - 1 || j < 1 || j >= sy - 1 || (is3 && (k < 1 || k >= sz - 1)) || (!is3 && k != 0) { return; }
            let p = *pressure.get(i, j, k);
            if flags.is_fluid_idx(idx as i64) {
                if flags.is_fluid(i - 1, j, k) { cell.x -= p - pressure.get(i - 1, j, k); }
                if flags.is_fluid(i, j - 1, k) { cell.y -= p - pressure.get(i, j - 1, k); }
                if is3 && flags.is_fluid(i, j, k - 1) { cell.z -= p - pressure.get(i, j, k - 1); }
                if flags.is_empty_cell(i - 1, j, k) { cell.x -= p; }
                if flags.is_empty_cell(i, j - 1, k) { cell.y -= p; }
                if is3 && flags.is_empty_cell(i, j, k - 1) { cell.z -= p; }
            } else if flags.is_empty_idx(idx as i64) && !flags.is_outflow_idx(idx as i64) {
                if flags.is_fluid(i - 1, j, k) { cell.x += pressure.get(i - 1, j, k); } else { cell.x = 0.0; }
                if flags.is_fluid(i, j - 1, k) { cell.y += pressure.get(i, j - 1, k); } else { cell.y = 0.0; }
                if is3 {
                    if flags.is_fluid(i, j, k - 1) { cell.z += pressure.get(i, j, k - 1); } else { cell.z = 0.0; }
                }
            }
        });
        return;
    }
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let idx = flags.base().index(i, j, k);
        let p = *pressure.get(i, j, k);
        let cell = vel.get_mut(i, j, k);
        if flags.is_fluid_idx(idx) {
            if flags.is_fluid(i - 1, j, k) { cell.x -= p - pressure.get(i - 1, j, k); }
            if flags.is_fluid(i, j - 1, k) { cell.y -= p - pressure.get(i, j - 1, k); }
            if is3 && flags.is_fluid(i, j, k - 1) { cell.z -= p - pressure.get(i, j, k - 1); }
            if flags.is_empty_cell(i - 1, j, k) { cell.x -= p; }
            if flags.is_empty_cell(i, j - 1, k) { cell.y -= p; }
            if is3 && flags.is_empty_cell(i, j, k - 1) { cell.z -= p; }
        } else if flags.is_empty_idx(idx) && !flags.is_outflow_idx(idx) {
            if flags.is_fluid(i - 1, j, k) { cell.x += pressure.get(i - 1, j, k); } else { cell.x = 0.0; }
            if flags.is_fluid(i, j - 1, k) { cell.y += pressure.get(i, j - 1, k); } else { cell.y = 0.0; }
            if is3 {
                if flags.is_fluid(i, j, k - 1) { cell.z += pressure.get(i, j, k - 1); } else { cell.z = 0.0; }
            }
        }
    }
}

pub fn apply_ghost_fluid_diagonal(a0: &mut RealGrid, flags: &FlagGrid, phi: &RealGrid, gf_clamp: Real) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    let (x, y, z) = (flags.get_stride_x(), flags.get_stride_y(), flags.get_stride_z());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let idx = flags.base().index(i, j, k);
        if !flags.is_fluid_idx(idx) { continue; }
        let iu = idx as usize;
        if flags.is_empty_cell(i - 1, j, k) { a0.data_mut()[iu] -= ghost_fluid_helper(idx, -x, phi, gf_clamp); }
        if flags.is_empty_cell(i + 1, j, k) { a0.data_mut()[iu] -= ghost_fluid_helper(idx, x, phi, gf_clamp); }
        if flags.is_empty_cell(i, j - 1, k) { a0.data_mut()[iu] -= ghost_fluid_helper(idx, -y, phi, gf_clamp); }
        if flags.is_empty_cell(i, j + 1, k) { a0.data_mut()[iu] -= ghost_fluid_helper(idx, y, phi, gf_clamp); }
        if is3 {
            if flags.is_empty_cell(i, j, k - 1) { a0.data_mut()[iu] -= ghost_fluid_helper(idx, -z, phi, gf_clamp); }
            if flags.is_empty_cell(i, j, k + 1) { a0.data_mut()[iu] -= ghost_fluid_helper(idx, z, phi, gf_clamp); }
        }
    }
}

pub fn kn_correct_velocity_ghost_fluid(vel: &mut VecGrid, flags: &FlagGrid, pressure: &RealGrid, phi: &RealGrid, gf_clamp: Real, curv: Option<&RealGrid>, surf_tens: Real) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    let (x, y, z) = (flags.get_stride_x(), flags.get_stride_y(), flags.get_stride_z());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let idx = flags.base().index(i, j, k);
        let p = pressure.data()[idx as usize];
        let cell = vel.get_mut(i, j, k);
        if flags.is_fluid_idx(idx) {
            if flags.is_empty_cell(i - 1, j, k) { cell.x += p * ghost_fluid_helper(idx, -x, phi, gf_clamp); }
            if flags.is_empty_cell(i, j - 1, k) { cell.y += p * ghost_fluid_helper(idx, -y, phi, gf_clamp); }
            if is3 && flags.is_empty_cell(i, j, k - 1) { cell.z += p * ghost_fluid_helper(idx, -z, phi, gf_clamp); }
        } else if flags.is_empty_idx(idx) && !flags.is_outflow_idx(idx) {
            if flags.is_fluid(i - 1, j, k) { let v = pressure.data()[(idx - x) as usize] * ghost_fluid_helper(idx - x, x, phi, gf_clamp); cell.x -= v; }
            else { cell.x = 0.0; }
            if flags.is_fluid(i, j - 1, k) { let v = pressure.data()[(idx - y) as usize] * ghost_fluid_helper(idx - y, y, phi, gf_clamp); cell.y -= v; }
            else { cell.y = 0.0; }
            if is3 {
                if flags.is_fluid(i, j, k - 1) { let v = pressure.data()[(idx - z) as usize] * ghost_fluid_helper(idx - z, z, phi, gf_clamp); cell.z -= v; }
                else { cell.z = 0.0; }
            }
        }
        if let Some(curv_g) = curv {
            let cell = vel.get_mut(i, j, k);
            if flags.is_fluid_idx(idx) {
                if flags.is_empty_cell(i - 1, j, k) { cell.x += surf_tens_helper(idx, -x, phi, curv_g, surf_tens, gf_clamp); }
                if flags.is_empty_cell(i, j - 1, k) { cell.y += surf_tens_helper(idx, -y, phi, curv_g, surf_tens, gf_clamp); }
                if is3 && flags.is_empty_cell(i, j, k - 1) { cell.z += surf_tens_helper(idx, -z, phi, curv_g, surf_tens, gf_clamp); }
            } else if flags.is_empty_idx(idx) && !flags.is_outflow_idx(idx) {
                if flags.is_fluid(i - 1, j, k) { cell.x -= surf_tens_helper(idx - x, x, phi, curv_g, surf_tens, gf_clamp); }
                if flags.is_fluid(i, j - 1, k) { cell.y -= surf_tens_helper(idx - y, y, phi, curv_g, surf_tens, gf_clamp); }
                if is3 && flags.is_fluid(i, j, k - 1) { cell.z -= surf_tens_helper(idx - z, z, phi, curv_g, surf_tens, gf_clamp); }
            }
        }
    }
}

pub fn kn_replace_clamped_ghost_fluid_vels(vel: &mut VecGrid, flags: &FlagGrid, phi: &RealGrid, gf_clamp: Real) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    let (x, y, z) = (flags.get_stride_x(), flags.get_stride_y(), flags.get_stride_z());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let idx = flags.base().index(i, j, k);
        if !flags.is_empty_idx(idx) { continue; }
        let iu = idx as usize;
        if flags.is_fluid(i - 1, j, k) && ghost_fluid_was_clamped(idx - x, x, phi, gf_clamp) {
            let v = vel.data()[(iu - x as usize)].x;
            vel.data_mut()[iu].x = v;
        }
        if flags.is_fluid(i, j - 1, k) && ghost_fluid_was_clamped(idx - y, y, phi, gf_clamp) {
            let v = vel.data()[(iu - y as usize)].y;
            vel.data_mut()[iu].y = v;
        }
        if is3 && flags.is_fluid(i, j, k - 1) && ghost_fluid_was_clamped(idx - z, z, phi, gf_clamp) {
            let v = vel.data()[(iu - z as usize)].z;
            vel.data_mut()[iu].z = v;
        }
        if flags.is_fluid(i + 1, j, k) && ghost_fluid_was_clamped(idx + x, -x, phi, gf_clamp) {
            let v = vel.data()[(iu + x as usize)].x;
            vel.data_mut()[iu].x = v;
        }
        if flags.is_fluid(i, j + 1, k) && ghost_fluid_was_clamped(idx + y, -y, phi, gf_clamp) {
            let v = vel.data()[(iu + y as usize)].y;
            vel.data_mut()[iu].y = v;
        }
        if is3 && flags.is_fluid(i, j, k + 1) && ghost_fluid_was_clamped(idx + z, -z, phi, gf_clamp) {
            let v = vel.data()[(iu + z as usize)].z;
            vel.data_mut()[iu].z = v;
        }
    }
}

pub fn count_empty_cells(flags: &FlagGrid) -> i32 {
    flags.data().iter().filter(|v| **v & crate::grid::cell_type::TYPE_EMPTY != 0).count() as i32
}

pub fn fix_pressure(fix_idx: i64, value: Real, rhs: &mut RealGrid, a0: &mut RealGrid, ai: &mut RealGrid, aj: &mut RealGrid, ak: &mut RealGrid) {
    let (x, y, z) = (ai.get_stride_x(), aj.get_stride_y(), ak.get_stride_z());
    rhs.data_mut()[(fix_idx + x) as usize] -= ai.data()[fix_idx as usize] * value;
    rhs.data_mut()[(fix_idx + y) as usize] -= aj.data()[fix_idx as usize] * value;
    rhs.data_mut()[(fix_idx - x) as usize] -= ai.data()[(fix_idx - x) as usize] * value;
    rhs.data_mut()[(fix_idx - y) as usize] -= aj.data()[(fix_idx - y) as usize] * value;
    if rhs.is_3d() {
        rhs.data_mut()[(fix_idx + z) as usize] -= ak.data()[fix_idx as usize] * value;
        rhs.data_mut()[(fix_idx - z) as usize] -= ak.data()[(fix_idx - z) as usize] * value;
    }
    rhs.data_mut()[fix_idx as usize] = value;
    a0.data_mut()[fix_idx as usize] = 1.0;
    ai.data_mut()[fix_idx as usize] = 0.0;
    aj.data_mut()[fix_idx as usize] = 0.0;
    ak.data_mut()[fix_idx as usize] = 0.0;
    ai.data_mut()[(fix_idx - x) as usize] = 0.0;
    aj.data_mut()[(fix_idx - y) as usize] = 0.0;
    if rhs.is_3d() { ak.data_mut()[(fix_idx - z) as usize] = 0.0; }
}

pub fn compute_pressure_rhs(rhs: &mut RealGrid, vel: &VecGrid, flags: &FlagGrid, phi: Option<&RealGrid>, per_cell_corr: Option<&RealGrid>, fractions: Option<&VecGrid>, obvel: Option<&VecGrid>, gf_clamp: Real, curv: Option<&RealGrid>, surf_tens: Real, enforce_compatibility: bool) {
    let (cnt, sum) = make_rhs(flags, rhs, vel, per_cell_corr, fractions, obvel, phi, curv, surf_tens, gf_clamp);
    if enforce_compatibility && cnt != 0 {
        rhs.add_const((-sum / cnt as f64) as Real);
    }
}

pub fn solve_pressure_system(rhs: &mut RealGrid, vel: &VecGrid, pressure: &mut RealGrid, flags: &FlagGrid, opts: &PressureOpts, phi: Option<&RealGrid>, fractions: Option<&VecGrid>, mg_static: &mut Option<Box<dyn MgPrecondition>>) -> Result<(), Error> {
    let size = pressure.get_size();
    let mk = || RealGrid::new(size, pressure.is_3d());
    let (mut a0, mut ai, mut aj, mut ak) = (mk(), mk(), mk(), mk());
    make_laplace_matrix(flags, &mut a0, &mut ai, &mut aj, &mut ak, fractions);
    if let Some(phi_g) = phi {
        apply_ghost_fluid_diagonal(&mut a0, flags, phi_g, opts.gf_clamp);
    }
    if opts.zero_pressure_fixing || opts.cg_accuracy < 1e-07 {
        crate::deb_msg!(2, "Warning - high CG accuracy with single-precision floating point accuracy might not converge...");
        let num_empty = count_empty_cells(flags);
        let mut fix_idx: i64 = -1;
        if num_empty == 0 {
            let top_center = Vec3i::new(flags.get_size_x() / 2, flags.get_size_y() - 1, if flags.is_3d() { flags.get_size_z() / 2 } else { 0 });
            let preferred = [top_center, top_center - Vec3i::new(0, 1, 0), top_center - Vec3i::new(0, 2, 0)];
            for pos in preferred.iter() {
                if flags.is_fluid_pos(*pos) { fix_idx = flags.base().index(pos.x, pos.y, pos.z); break; }
            }
            if fix_idx < 0 {
                'outer: for (i, j, k) in kernel::for_ijk_bnd(size.x, size.y, size.z, flags.is_3d(), 1) {
                    if flags.is_fluid(i, j, k) {
                        fix_idx = flags.base().index(i, j, k);
                        break 'outer;
                    }
                }
            }
        }
        if fix_idx >= 0 {
            fix_pressure(fix_idx, 0.0, rhs, &mut a0, &mut ai, &mut aj, &mut ak);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::deb_msg!(2, "Pinning pressure of cell {} to zero", fix_idx));
        }
    }
    let mode = if vel.is_3d() { ApplyMat::Matrix3D } else { ApplyMat::Matrix2D };
    let mut cg = GridCg::new(pressure.clone(), rhs.clone(), mk(), mk(), flags.clone(), mk(), a0, ai, aj, ak, mode);
    cg.set_accuracy(opts.cg_accuracy);
    cg.set_use_l2_norm(opts.use_l2_norm);
    let max_iter: i32;
    let mut mg_box: Option<Box<dyn MgPrecondition>> = None;
    if opts.preconditioner == PC_NONE || opts.preconditioner == PC_MIC {
        max_iter = (opts.cg_max_iter_fac * flags.get_size().max() as Real) as i32 * (if flags.is_3d() { 1 } else { 4 });
        if opts.preconditioner == PC_MIC {
            cg.set_ic_preconditioner(PreconditionType::PCMICP, mk(), mk(), mk(), mk())?;
        }
    } else {
        max_iter = 100;
        if opts.preconditioner == PC_MG_DYNAMIC {
            *mg_static = None;
        }
        let mg = match mg_static.take() {
            Some(m) => m,
            None => Box::new(GridMg::new(size)) as Box<dyn MgPrecondition>,
        };
        cg.set_mg_preconditioner(PreconditionType::PCMGP, mg)?;
    }
    for iter in 0..max_iter {
        if !cg.iterate()? { break; }
        crate::deb_msg!(9, "FluidSolver::solvePressure iteration {}, residual: {}", iter, cg.get_res_norm());
    }
    crate::deb_msg!(2, "FluidSolver::solvePressure done. Iterations:{}, residual:{}", cg.get_iterations(), cg.get_res_norm());
    if opts.preconditioner == PC_MG_STATIC {
        mg_box = cg.take_mg();
    }
    let solved = cg.into_dst();
    *pressure = solved;
    if opts.preconditioner == PC_MG_STATIC {
        *mg_static = mg_box;
    }
    Ok(())
}

pub fn correct_velocity(vel: &mut VecGrid, pressure: &RealGrid, flags: &FlagGrid, phi: Option<&RealGrid>, gf_clamp: Real, curv: Option<&RealGrid>, surf_tens: Real) {
    kn_correct_velocity(flags, vel, pressure);
    if let Some(phi_g) = phi {
        kn_correct_velocity_ghost_fluid(vel, flags, pressure, phi_g, gf_clamp, curv, surf_tens);
        kn_replace_clamped_ghost_fluid_vels(vel, flags, phi_g, gf_clamp);
    }
}

pub fn solve_pressure(vel: &mut VecGrid, pressure: &mut RealGrid, flags: &FlagGrid, opts: &PressureOpts, phi: Option<&RealGrid>, per_cell_corr: Option<&RealGrid>, fractions: Option<&VecGrid>, obvel: Option<&VecGrid>, curv: Option<&RealGrid>, ret_rhs: Option<&mut RealGrid>, mg_static: &mut Option<Box<dyn MgPrecondition>>) -> Result<(), Error> {
    let mut rhs = RealGrid::new(vel.get_size(), vel.is_3d());
    compute_pressure_rhs(&mut rhs, vel, flags, phi, per_cell_corr, fractions, obvel, opts.gf_clamp, curv, opts.surf_tens, opts.enforce_compatibility);
    solve_pressure_system(&mut rhs, vel, pressure, flags, opts, phi, fractions, mg_static)?;
    correct_velocity(vel, pressure, flags, phi, opts.gf_clamp, curv, opts.surf_tens);
    if let Some(out) = ret_rhs { out.copy_from(&rhs, true)?; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commonkernels::divergence_op_mac;
    use crate::grid::cell_type::*;
    fn fluid_case(n: i32) -> (FlagGrid, VecGrid) {
        let size = Vec3i::new(n, n, n);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.init_domain(1, "xXyYzZ", "", "", "", None);
        flags.fill_grid(TYPE_FLUID);
        let mut vel = VecGrid::mac_new(size, true);
        for k in 0..n { for j in 0..n { for i in 0..n {
            vel.set(i, j, k, Vec3::new((i as Real - 4.0) * 0.2, (j as Real - 4.0) * 0.1, 0.0));
        } } }
        (flags, vel)
    }
    fn const_vel(flags: &FlagGrid) -> VecGrid {
        let size = flags.get_size();
        let mut vel = VecGrid::mac_new(size, true);
        vel.set_const(Vec3::new(0.3, -0.1, 0.2));
        vel
    }
    #[test] fn rhs_divergence() {
        let (flags, vel) = fluid_case(9);
        let size = flags.get_size();
        let mut rhs = RealGrid::new(size, true);
        let (cnt, _sum) = make_rhs(&flags, &mut rhs, &vel, None, None, None, None, None, 0.0, 1e-4);
        assert!(cnt > 0);
        assert!(rhs[(4, 4, 4)].abs() > 0.1, "rhs {}", rhs[(4, 4, 4)]);
        assert_eq!(rhs[(0, 0, 0)], 0.0);
    }
    #[test] fn projection_reduces_divergence() {
        let (flags, mut vel) = fluid_case(9);
        let size = flags.get_size();
        let phi = |i: i32, j: i32, k: i32| -> Real {
            let (x, y, z) = (i as Real - 4.0, j as Real - 4.0, k as Real - 4.0);
            x * x + y * y + z * z
        };
        for k in 0..size.z { for j in 0..size.y { for i in 0..size.x {
            let gx = if i > 0 && flags.is_fluid(i, j, k) && flags.is_fluid(i - 1, j, k) { phi(i, j, k) - phi(i - 1, j, k) } else { 0.0 };
            let gy = if j > 0 && flags.is_fluid(i, j, k) && flags.is_fluid(i, j - 1, k) { phi(i, j, k) - phi(i, j - 1, k) } else { 0.0 };
            let gz = if k > 0 && flags.is_fluid(i, j, k) && flags.is_fluid(i, j, k - 1) { phi(i, j, k) - phi(i, j, k - 1) } else { 0.0 };
            vel.set(i, j, k, Vec3::new(gx, gy, gz));
        } } }
        let mut div0 = RealGrid::new(size, true);
        divergence_op_mac(&mut div0, &vel);
        let before = div0.get_l2(1);
        assert!(before > 1.0);
        let mut pressure = RealGrid::new(size, true);
        let opts = PressureOpts { preconditioner: PC_NONE, cg_max_iter_fac: 40.0, cg_accuracy: 1e-6, ..Default::default() };
        let mut mg_cache: Option<Box<dyn MgPrecondition>> = None;
        solve_pressure(&mut vel, &mut pressure, &flags, &opts, None, None, None, None, None, None, &mut mg_cache).unwrap();
        let mut div1 = RealGrid::new(size, true);
        divergence_op_mac(&mut div1, &vel);
        let after = div1.get_l2(1);
        assert!(after < before * 0.5, "div {before} -> {after}");
        assert!(pressure.data().iter().all(|v| v.is_finite()));
    }
    #[test] fn mg_and_ghost_paths() {
        let (flags, mut vel) = fluid_case(9);
        let size = flags.get_size();
        let mut pressure = RealGrid::new(size, true);
        let opts = PressureOpts { preconditioner: PC_MG_DYNAMIC, ..Default::default() };
        let mut cache: Option<Box<dyn MgPrecondition>> = None;
        solve_pressure(&mut vel, &mut pressure, &flags, &opts, None, None, None, None, None, None, &mut cache).unwrap();
        assert!(cache.is_none());
        let mut vel2 = const_vel(&flags);
        let mut phi = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            let p = Vec3::new(i as Real + 0.5 - 4.5, j as Real + 0.5 - 4.5, k as Real + 0.5 - 4.5);
            phi.set(i, j, k, crate::vectorbase::norm(p) - 2.0);
        } } }
        let mut flags2 = flags.clone();
        flags2.update_from_levelset(&phi);
        let mut pressure2 = RealGrid::new(size, true);
        let mut cache2: Option<Box<dyn MgPrecondition>> = None;
        solve_pressure(&mut vel2, &mut pressure2, &flags2, &opts, Some(&phi), None, None, None, None, None, &mut cache2).unwrap();
        assert!(pressure2.data().iter().all(|v| v.is_finite()));
        assert!(vel2.data().iter().all(|v| v.is_valid()));
    }
    #[test] fn fix_pressure_trivializes() {
        let size = Vec3i::new(5, 5, 5);
        let mk = || RealGrid::new(size, true);
        let (mut rhs, mut a0, mut ai, mut aj, mut ak) = (mk(), mk(), mk(), mk(), mk());
        rhs.set_const(1.0); a0.set_const(6.0); ai.set_const(-1.0); aj.set_const(-1.0); ak.set_const(-1.0);
        let idx = 2 + 5 * 2 + 25 * 2;
        fix_pressure(idx, 0.0, &mut rhs, &mut a0, &mut ai, &mut aj, &mut ak);
        assert_eq!(a0[idx as usize], 1.0);
        assert_eq!(rhs[idx as usize], 0.0);
        assert_eq!(ai[idx as usize], 0.0);
    }
}
