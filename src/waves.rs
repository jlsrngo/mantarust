//! Port of upstream source/plugin/waves.cpp.
//! Deviations: dt explicit in cgSolveWE (upstream solver parent);
//! GridCg owns its grids, recovered via into_dst().

use crate::conjugategrad::{apply_matrix_2d, make_laplace_matrix, ApplyMat, GridCg};
use crate::grid::{FlagGrid, RealGrid};
use crate::kernel;
use crate::vectorbase::Real;

/// Upstream knCalcSecDeriv2d kernel (bnd=1).
pub fn kn_calc_sec_deriv_2d(v: &RealGrid, ret: &mut RealGrid) {
    let (sx, sy, sz, is3) = (v.get_size_x(), v.get_size_y(), v.get_size_z(), v.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let val = -4.0 * v.get(i, j, k)
            + v.get(i - 1, j, k) + v.get(i + 1, j, k)
            + v.get(i, j - 1, k) + v.get(i, j + 1, k);
        ret.set(i, j, k, val);
    }
}
/// Upstream calcSecDeriv2d.
pub fn calc_sec_deriv_2d(v: &RealGrid, curv: &mut RealGrid) {
    kn_calc_sec_deriv_2d(v, curv);
}

/// Upstream knTotalSum kernel (bnd=1, reduce=+).
pub fn kn_total_sum(h: &RealGrid) -> f64 {
    let (sx, sy, sz, is3) = (h.get_size_x(), h.get_size_y(), h.get_size_z(), h.is_3d());
    let mut sum = 0.0f64;
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        sum += *h.get(i, j, k) as f64;
    }
    sum
}
/// Upstream totalSum.
pub fn total_sum(height: &RealGrid) -> Real {
    kn_total_sum(height) as Real
}
/// Upstream normalizeSumTo.
pub fn normalize_sum_to(height: &mut RealGrid, target: Real) {
    let sum = kn_total_sum(height);
    let factor = target as f64 / sum;
    height.mult_const(factor as Real);
}

/// Upstream MakeRhsWE kernel (bnd=1).
pub fn make_rhs_we(_flags: &FlagGrid, rhs: &mut RealGrid, ut: &RealGrid, utm1: &RealGrid, s: Real, crank_nic: bool) {
    let (sx, sy, sz, is3) = (rhs.get_size_x(), rhs.get_size_y(), rhs.get_size_z(), rhs.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let mut v = 2.0 * ut.get(i, j, k) - utm1.get(i, j, k);
        if crank_nic {
            v += s * (-4.0 * ut.get(i, j, k) + ut.get(i - 1, j, k) + ut.get(i + 1, j, k) + ut.get(i, j - 1, k) + ut.get(i, j + 1, k));
        }
        rhs.set(i, j, k, v);
    }
}

/// Upstream cgSolveWE (dt explicit).
pub fn cg_solve_we(flags: &FlagGrid, ut: &mut RealGrid, utm1: &mut RealGrid, out: &mut RealGrid, crank_nic: bool, c_sqr: Real, cg_max_iter_fac: Real, cg_accuracy: Real, dt: Real) {
    let size = flags.get_size();
    let is3 = flags.is_3d();
    let (mut a0, mut ai, mut aj, mut ak) = (RealGrid::new(size, is3), RealGrid::new(size, is3), RealGrid::new(size, is3), RealGrid::new(size, is3));
    make_laplace_matrix(flags, &mut a0, &mut ai, &mut aj, &mut ak, None);
    let s = dt * dt * c_sqr * 0.5;
    for idx in 0..a0.len() {
        ai.data_mut()[idx] *= s;
        aj.data_mut()[idx] *= s;
        ak.data_mut()[idx] *= s;
        a0.data_mut()[idx] *= s;
        a0.data_mut()[idx] += 1.0;
    }
    let mut rhs = RealGrid::new(size, is3);
    rhs.clear();
    make_rhs_we(flags, &mut rhs, ut, utm1, s, crank_nic);
    out.clear();
    let max_iter = (cg_max_iter_fac * flags.get_size().max() as Real) as i32 * (if is3 { 1 } else { 4 });
    let apply_mat = if is3 { ApplyMat::Matrix3D } else { ApplyMat::Matrix2D };
    let mut gcg = GridCg::new(
        out.clone(), rhs, RealGrid::new(size, is3), RealGrid::new(size, is3),
        flags.clone(), RealGrid::new(size, is3), a0, ai, aj, ak, apply_mat,
    );
    gcg.set_accuracy(cg_accuracy);
    for _iter in 0..max_iter {
        match gcg.iterate() {
            Ok(false) => break,
            _ => {}
        }
    }
    crate::deb_msg!(1, "cgSolveWaveEq iterations: {}, res: {}", gcg.get_iterations(), gcg.get_sigma());
    let solution = gcg.into_dst();
    *out = solution.clone();
    let _ = utm1.swap(ut);
    let _ = ut.copy_from(&solution, true);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::TYPE_FLUID;
    use crate::vectorbase::Vec3i;

    #[test] fn sec_deriv_and_sums_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut v = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            v.set(i, j, k, (i * i + j * j) as Real);
        } } }
        let mut ret = RealGrid::new(size, true);
        ret.set_const(7.0);
        calc_sec_deriv_2d(&v, &mut ret);
        assert_eq!(ret[(4, 4, 4)], 4.0);
        assert_eq!(ret[(0, 0, 0)], 7.0);
        let mut h = RealGrid::new(size, true);
        h.set_const(1.0);
        h.set(0, 4, 4, 100.0);
        assert_eq!(total_sum(&h), 343.0);
        normalize_sum_to(&mut h, 686.0);
        assert_eq!(h[(4, 4, 4)], 2.0);
        assert_eq!(h[(0, 4, 4)], 200.0);
    }

    #[test] fn rhs_exact() {
        let size = Vec3i::new(9, 9, 9);
        let flags = FlagGrid::flag_new(size, true);
        let mut ut = RealGrid::new(size, true);
        ut.set_const(2.0);
        let mut utm1 = RealGrid::new(size, true);
        utm1.set_const(1.0);
        let mut rhs = RealGrid::new(size, true);
        rhs.set_const(-9.0);
        make_rhs_we(&flags, &mut rhs, &ut, &utm1, 0.5, false);
        assert_eq!(rhs[(4, 4, 4)], 3.0);
        assert_eq!(rhs[(0, 0, 0)], -9.0);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            ut.set(i, j, k, (i * i + j * j) as Real);
        } } }
        utm1.set_const(0.0);
        make_rhs_we(&flags, &mut rhs, &ut, &utm1, 0.5, true);
        assert_eq!(rhs[(4, 4, 4)], 66.0);
    }

    #[test] fn cg_solve_exact_and_swap() {
        // 2D flags
        let size = Vec3i::new(5, 5, 1);
        let mut flags = FlagGrid::flag_new(size, false);
        flags.set_const(TYPE_FLUID);
        let mut ut = RealGrid::new(size, false);
        ut.set_const(1.0);
        let mut utm1 = RealGrid::new(size, false);
        utm1.set_const(5.0);
        let mut out = RealGrid::new(size, false);
        cg_solve_we(&flags, &mut ut, &mut utm1, &mut out, false, 0.5, 1.5, 1e-5, 1.0);
        // swap semantics: utm1 holds old ut exactly; ut holds solution == out
        assert!(utm1.data().iter().all(|v| *v == 1.0));
        assert_eq!(ut.data(), out.data());
        assert!(ut.data().iter().all(|v| v.is_finite()));
        // independently verify A * ut == rhs at the center cell
        let (mut a0, mut ai, mut aj, mut ak) = (RealGrid::new(size, false), RealGrid::new(size, false), RealGrid::new(size, false), RealGrid::new(size, false));
        make_laplace_matrix(&flags, &mut a0, &mut ai, &mut aj, &mut ak, None);
        let s = 0.25f32;
        for idx in 0..a0.len() {
            ai.data_mut()[idx] *= s;
            aj.data_mut()[idx] *= s;
            ak.data_mut()[idx] *= s;
            a0.data_mut()[idx] = a0.data()[idx] * s + 1.0;
        }
        let mut applied = RealGrid::new(size, false);
        apply_matrix_2d(&flags, &mut applied, &ut, &a0, &ai, &aj);
        assert!((applied[(2, 2, 0)] + 3.0).abs() < 1e-3, "{}", applied[(2, 2, 0)]);
    }
}