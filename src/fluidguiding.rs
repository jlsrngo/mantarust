//! Port of upstream source/plugin/fluidguiding.cpp.
//! Deviations: blur globals (gBlurPrecomputed/gBlurKernelRadius/
//! gBlurKernel) are thread_locals; upsteam assertMsg -> panic;
//! solvePressure call becomes pressure::solve_pressure with
//! PressureOpts (MG cache threaded through iterations, Result propagated).

use crate::grid::{FlagGrid, RealGrid, VecGrid};
use crate::kernel;
use crate::pressure::{solve_pressure, PressureOpts};
use crate::rcmatrix::RcMatrix;
use crate::vectorbase::{Real, Vec3, Vec3i};
use std::cell::RefCell;

thread_local! {
    static BLUR_PRECOMPUTED: RefCell<bool> = RefCell::new(false);
    static BLUR_KERNEL_RADIUS: RefCell<i64> = RefCell::new(-1);
    static BLUR_KERNEL: RefCell<RcMatrix> = RefCell::new(RcMatrix::new());
}

fn add_scaled_real(grid: &mut VecGrid, a: &VecGrid, factor: Real) {
    for (c, o) in grid.data_mut().iter_mut().zip(a.data().iter()) {
        *c += *o * factor;
    }
}
fn mult_const_real(grid: &mut VecGrid, f: Real) {
    for c in grid.data_mut().iter_mut() { *c *= f; }
}

/// Upstream get1DGaussianBlurKernel.
pub fn get_1d_gaussian_blur_kernel(n: i64, sigma: i32) -> RcMatrix {
    let sigma_r = sigma as Real;
    let mut g = RcMatrix::with_size(n, 0);
    let mut sum_g = 0.0f32;
    for j in 0..n {
        let x = -((n - 1) as Real) * 0.5;
        let y = j as Real - ((n - 1) as Real) * 0.5;
        let v = 1.0 / (2.0 * core::f32::consts::PI * sigma_r * sigma_r) * (-(x * x + y * y) / (2.0 * sigma_r * sigma_r)).exp();
        g.add_to_element(0, j, v);
        sum_g += g.get(0, j);
    }
    g.mul_scalar((1.0 / sum_g) as f64)
}

/// Upstream apply1DKernelDirX kernel.
pub fn apply_1d_kernel_dir_x(input: &VecGrid, out: &mut VecGrid, kernel: &RcMatrix) {
    let (sx, sy, sz, is3) = (out.get_size_x(), out.get_size_y(), out.get_size_z(), out.is_3d());
    let nx = input.get_size_x();
    let kn = kernel.n;
    let k_centre = kn / 2;
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let mut ind = kn - 1;
        let mut ii = i as i64 - k_centre;
        for _m in 0..kn {
            if ii < 0 {
                // skip (upstream continue)
            } else if ii >= nx as i64 {
                break;
            } else {
                let iv = *input.get(ii as i32, j, k);
                let w = kernel.get(0, ind);
                *out.get_mut(i, j, k) += iv * w;
            }
            ind -= 1;
            ii += 1;
        }
    }
}

/// Upstream apply1DKernelDirY kernel.
pub fn apply_1d_kernel_dir_y(input: &VecGrid, out: &mut VecGrid, kernel: &RcMatrix) {
    let (sx, sy, sz, is3) = (out.get_size_x(), out.get_size_y(), out.get_size_z(), out.is_3d());
    let ny = input.get_size_y();
    let kn = kernel.n;
    let k_centre = kn / 2;
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let mut ind = kn - 1;
        let mut jj = j as i64 - k_centre;
        for _m in 0..kn {
            if jj < 0 {
            } else if jj >= ny as i64 {
                break;
            } else {
                let iv = *input.get(i, jj as i32, k);
                let w = kernel.get(0, ind);
                *out.get_mut(i, j, k) += iv * w;
            }
            ind -= 1;
            jj += 1;
        }
    }
}

/// Upstream apply1DKernelDirZ kernel.
pub fn apply_1d_kernel_dir_z(input: &VecGrid, out: &mut VecGrid, kernel: &RcMatrix) {
    let (sx, sy, sz, is3) = (out.get_size_x(), out.get_size_y(), out.get_size_z(), out.is_3d());
    let nz = input.get_size_z();
    let kn = kernel.n;
    let k_centre = kn / 2;
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let mut ind = kn - 1;
        let mut kk = k as i64 - k_centre;
        for _m in 0..kn {
            if kk < 0 {
            } else if kk >= nz as i64 {
                break;
            } else {
                let iv = *input.get(i, j, kk as i32);
                let w = kernel.get(0, ind);
                *out.get_mut(i, j, k) += iv * w;
            }
            ind -= 1;
            kk += 1;
        }
    }
}

/// Upstream applySeparableKernel2D.
pub fn apply_separable_kernel_2d(grid: &mut VecGrid, flags: &FlagGrid, kernel: &RcMatrix) {
    let size = grid.get_size();
    let is3 = grid.is_3d();
    let mut orig = VecGrid::mac_new(size, is3);
    let _ = orig.copy_from(grid, true);
    let mut grid_x = VecGrid::mac_new(size, is3);
    apply_1d_kernel_dir_x(grid, &mut grid_x, kernel);
    let mut grid_xy = VecGrid::mac_new(size, is3);
    apply_1d_kernel_dir_y(&grid_x, &mut grid_xy, kernel);
    let _ = grid.copy_from(&grid_xy, true);
    let (sx, sy, sz) = (size.x, size.y, size.z);
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if (i > 0 && flags.is_obstacle(i - 1, j, k)) || (j > 0 && flags.is_obstacle(i, j - 1, k)) || flags.is_obstacle(i, j, k) {
            let v = *orig.get(i, j, k);
            grid.set(i, j, k, v);
        }
    }
}

/// Upstream applySeparableKernel3D.
pub fn apply_separable_kernel_3d(grid: &mut VecGrid, flags: &FlagGrid, kernel: &RcMatrix) {
    let size = grid.get_size();
    let is3 = grid.is_3d();
    let mut orig = VecGrid::mac_new(size, is3);
    let _ = orig.copy_from(grid, true);
    let mut grid_x = VecGrid::mac_new(size, is3);
    apply_1d_kernel_dir_x(grid, &mut grid_x, kernel);
    let mut grid_xy = VecGrid::mac_new(size, is3);
    apply_1d_kernel_dir_y(&grid_x, &mut grid_xy, kernel);
    let mut grid_xyz = VecGrid::mac_new(size, is3);
    apply_1d_kernel_dir_z(&grid_xy, &mut grid_xyz, kernel);
    let _ = grid.copy_from(&grid_xyz, true);
    let (sx, sy, sz) = (size.x, size.y, size.z);
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if (i > 0 && flags.is_obstacle(i - 1, j, k)) || (j > 0 && flags.is_obstacle(i, j - 1, k)) || (k > 0 && flags.is_obstacle(i, j, k - 1)) || flags.is_obstacle(i, j, k) {
            let v = *orig.get(i, j, k);
            grid.set(i, j, k, v);
        }
    }
}

/// Upstream applySeparableKernel.
pub fn apply_separable_kernel(grid: &mut VecGrid, flags: &FlagGrid, kernel: &RcMatrix) {
    if !grid.is_3d() {
        apply_separable_kernel_2d(grid, flags, kernel);
    } else {
        apply_separable_kernel_3d(grid, flags, kernel);
    }
}

/// Upstream getRNorm.
pub fn get_r_norm(x: &VecGrid, z: &VecGrid) -> Real {
    let mut r = VecGrid::mac_new(x.get_size(), x.is_3d());
    let _ = r.copy_from(x, true);
    r.sub(z);
    r.get_max_abs()
}

/// Upstream getSNorm.
pub fn get_s_norm(rho: Real, z: &VecGrid, z_prev: &VecGrid) -> Real {
    let mut s = VecGrid::mac_new(z_prev.get_size(), z_prev.is_3d());
    let _ = s.copy_from(z_prev, true);
    s.sub(z);
    mult_const_real(&mut s, rho);
    s.get_max_abs()
}

/// Upstream getEpsPri.
pub fn get_eps_pri(eps_abs: Real, eps_rel: Real, x: &VecGrid, z: &VecGrid) -> Real {
    let max_norm = x.get_max_abs().max(z.get_max_abs());
    (if x.is_3d() { 3.0 } else { 2.0f32 }).sqrt() * eps_abs + eps_rel * max_norm
}

/// Upstream getEpsDual.
pub fn get_eps_dual(eps_abs: Real, eps_rel: Real, y: &VecGrid) -> Real {
    (if y.is_3d() { 3.0 } else { 2.0f32 }).sqrt() * eps_abs + eps_rel * y.get_max_abs()
}

/// Upstream getSpiralVelocity.
pub fn get_spiral_velocity(flags: &FlagGrid, vel: &mut VecGrid, strength: Real, with_3d: bool) {
    let nx = flags.get_size_x();
    let ny = flags.get_size_y();
    let nz = if with_3d { flags.get_size_z() } else { 1 };
    let mid_x = 0.5 * (nx - 1) as Real;
    let mid_y = 0.5 * (ny - 1) as Real;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let diff_x = mid_x - i as Real;
                let diff_y = mid_y - j as Real;
                let hypotenuse = (diff_x * diff_x + diff_y * diff_y).sqrt();
                if hypotenuse > 0.0 {
                    let cell = vel.get_mut(i, j, k);
                    cell.x = diff_y / hypotenuse;
                    cell.y = -diff_x / hypotenuse;
                }
            }
        }
    }
    mult_const_real(vel, strength);
}

/// Upstream setGradientYWeight.
pub fn set_gradient_y_weight(w: &mut RealGrid, min_y: i32, max_y: i32, val_at_min: Real, val_at_max: Real) {
    let (sx, sy, sz, is3) = (w.get_size_x(), w.get_size_y(), w.get_size_z(), w.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if min_y <= j && j <= max_y {
            let mut val = val_at_min;
            if val_at_max != val_at_min {
                let ratio = (j - min_y) as Real / (max_y - min_y) as Real;
                val = ratio * val_at_max + (1.0 - ratio) * val_at_min;
            }
            w.set(i, j, k, val);
        }
    }
}

/// Upstream applySeparableGaussianBlur.
pub fn apply_separable_gaussian_blur(grid: &mut VecGrid, flags: &FlagGrid, kernel: &RcMatrix) {
    let precomputed = BLUR_PRECOMPUTED.with(|b| *b.borrow());
    assert!(precomputed, "Error - blue kernel not precomputed");
    apply_separable_kernel(grid, flags, kernel);
}

/// Upstream ADMM_precompute_Separable.
pub fn admm_precompute_separable(blur_radius: i32) {
    let precomputed = BLUR_PRECOMPUTED.with(|b| *b.borrow());
    if precomputed {
        let existing = BLUR_KERNEL_RADIUS.with(|r| *r.borrow());
        assert!(existing == blur_radius as i64, "More than a single blur radius not supported at the moment.");
        return;
    }
    let kernel_size = 2 * blur_radius + 1;
    let kernel = get_1d_gaussian_blur_kernel(kernel_size as i64, kernel_size);
    BLUR_KERNEL.with(|k| *k.borrow_mut() = kernel);
    BLUR_KERNEL_RADIUS.with(|r| *r.borrow_mut() = blur_radius as i64);
    BLUR_PRECOMPUTED.with(|b| *b.borrow_mut() = true);
}

fn blur_kernel_global() -> RcMatrix {
    BLUR_KERNEL.with(|k| k.borrow().clone())
}

/// Upstream applyApproxInvM.
pub fn apply_approx_inv_m(v: &mut VecGrid, flags: &FlagGrid, inv_a: &VecGrid) {
    let mut v_new = VecGrid::mac_new(v.get_size(), v.is_3d());
    let _ = v_new.copy_from(v, true);
    v_new.mult(inv_a);
    let kernel = blur_kernel_global();
    apply_separable_gaussian_blur(&mut v_new, flags, &kernel);
    apply_separable_gaussian_blur(&mut v_new, flags, &kernel);
    mult_const_real(&mut v_new, 2.0);
    v_new.mult(inv_a);
    v.mult(inv_a);
    v.sub(&v_new);
}

/// Upstream precomputeQ.
pub fn precompute_q(q: &mut VecGrid, flags: &FlagGrid, vel_t_region: &VecGrid, vel_c: &VecGrid, kernel: &RcMatrix, sigma: Real) {
    let _ = q.copy_from(vel_t_region, true);
    q.sub(vel_c);
    apply_separable_gaussian_blur(q, flags, kernel);
    apply_separable_gaussian_blur(q, flags, kernel);
    mult_const_real(q, 2.0);
    add_scaled_real(q, vel_c, -sigma);
}

/// Upstream precomputeInvA.
pub fn precompute_inv_a(inv_a: &mut VecGrid, weight: &RealGrid, sigma: Real) {
    for idx in 0..inv_a.len() {
        let w = weight.data()[idx];
        let mut val = 2.0 * w * w + sigma;
        if val < 0.01 { val = 0.01; }
        let inv_val = 1.0 / val;
        inv_a.data_mut()[idx] = Vec3::splat(inv_val);
    }
}

/// Upstream prox_f.
pub fn prox_f(v: &mut VecGrid, flags: &FlagGrid, q: &VecGrid, vel_c: &VecGrid, sigma: Real, inv_a: &VecGrid) {
    mult_const_real(v, sigma);
    v.add(q);
    apply_approx_inv_m(v, flags, inv_a);
    v.add(vel_c);
}

/// Upstream PD_fluid_guiding.
#[allow(clippy::too_many_arguments)]
pub fn pd_fluid_guiding(vel: &mut VecGrid, vel_t: &VecGrid, pressure: &mut RealGrid, flags: &FlagGrid, weight: &RealGrid, blur_radius: i32, theta: Real, tau: Real, sigma: Real, eps_rel: Real, eps_abs: Real, max_iters: i32, phi: Option<&RealGrid>, per_cell_corr: Option<&RealGrid>, fractions: Option<&VecGrid>, obvel: Option<&VecGrid>, gf_clamp: Real, cg_max_iter_fac: Real, cg_accuracy: Real, preconditioner: i32, zero_pressure_fixing: bool, curv: Option<&RealGrid>, surf_tens: Real) -> Result<(), crate::general::Error> {
    let size = vel.get_size();
    let is3 = vel.is_3d();
    let mk = || VecGrid::mac_new(size, is3);
    let mut vel_c = mk();
    let _ = vel_c.copy_from(vel, true);
    let (mut x, mut y, mut z, mut x0, mut z0) = (mk(), mk(), mk(), mk(), mk());
    admm_precompute_separable(blur_radius);
    let kernel = blur_kernel_global();
    let mut q = mk();
    precompute_q(&mut q, flags, vel_t, &vel_c, &kernel, sigma);
    let mut inv_a = mk();
    precompute_inv_a(&mut inv_a, weight, sigma);
    let mut mg_static: Option<Box<dyn crate::conjugategrad::MgPrecondition>> = None;
    let mut iter = 0i32;
    for it in 0..max_iters {
        iter = it;
        let _ = x0.copy_from(&x, true);
        mult_const_real(&mut x, 1.0 / sigma);
        x.add(&y);
        prox_f(&mut x, flags, &q, &vel_c, sigma, &inv_a);
        mult_const_real(&mut x, -sigma);
        add_scaled_real(&mut x, &y, sigma);
        x.add(&x0);
        let _ = z0.copy_from(&z, true);
        add_scaled_real(&mut z, &x, -tau);
        let opts = PressureOpts {
            cg_accuracy,
            gf_clamp,
            cg_max_iter_fac,
            preconditioner,
            enforce_compatibility: false,
            use_l2_norm: false,
            zero_pressure_fixing,
            surf_tens,
        };
        solve_pressure(&mut z, pressure, flags, &opts, phi, per_cell_corr, fractions, obvel, curv, None, &mut mg_static)?;
        let _ = y.copy_from(&z, true);
        y.sub(&z0);
        mult_const_real(&mut y, theta);
        y.add(&z);
        let stop = it > 0 && get_r_norm(&z, &z0) < get_eps_dual(eps_abs, eps_rel, &z);
        if stop || it == max_iters - 1 {
            break;
        }
    }
    let _ = vel.copy_from(&z, true);
    crate::deb_msg!(1, "PD_fluid_guiding iterations: {}", iter);
    Ok(())
}

/// Upstream releaseBlurPrecomp.
pub fn release_blur_precomp() {
    BLUR_PRECOMPUTED.with(|b| *b.borrow_mut() = false);
    BLUR_KERNEL_RADIUS.with(|r| *r.borrow_mut() = -1);
    BLUR_KERNEL.with(|k| *k.borrow_mut() = RcMatrix::new());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    use crate::vectorbase::Vec3i;

    #[test] fn gaussian_kernel_exact() {
        let k = get_1d_gaussian_blur_kernel(5, 2);
        let expect = {
            let mut v = [0.0f32; 5];
            let mut s = 0.0f32;
            for j in 0..5 {
                let y = j as Real - 2.0;
                v[j as usize] = (-(4.0 + y * y) / 8.0).exp();
                s += v[j as usize];
            }
            for x in v.iter_mut() { *x /= s; }
            v
        };
        let mut sum = 0.0f32;
        for j in 0..5 {
            let got = k.get(0, j);
            assert!((got - expect[j as usize]).abs() < 1e-6, "{} vs {}", got, expect[j as usize]);
            sum += got;
        }
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test] fn kernel_dir_and_blur_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut input = VecGrid::mac_new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            input.set(i, j, k, Vec3::new(i as Real, 0.0, 0.0));
        } } }
        let mut kernel = RcMatrix::with_size(3, 0);
        kernel.set_element(0, 0, 0.1);
        kernel.set_element(0, 1, 0.7);
        kernel.set_element(0, 2, 0.2);
        let mut out = VecGrid::mac_new(size, true);
        apply_1d_kernel_dir_x(&input, &mut out, &kernel);
        // out(4) = in(3)*k2 + in(4)*k1 + in(5)*k0 = 3*.2+4*.7+5*.1 = 3.9
        assert!((out[(4, 4, 4)].x - 3.9).abs() < 1e-6, "{}", out[(4, 4, 4)].x);
        // out(0) = in(0)*k1 + in(1)*k0 = 0 + 0.1
        assert!((out[(0, 4, 4)].x - 0.1).abs() < 1e-6);
        // separable blur with obstacle restore, quadratic field
        let mut grid = VecGrid::mac_new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            grid.set(i, j, k, Vec3::new((i * i) as Real, 0.0, 0.0));
        } } }
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        flags.set(4, 4, 4, TYPE_OBSTACLE);
        flags.set(3, 4, 4, TYPE_OBSTACLE);
        let gk = get_1d_gaussian_blur_kernel(3, 2);
        apply_separable_kernel(&mut grid, &flags, &gk);
        assert_eq!(grid[(4, 4, 4)].x, 16.0);
        assert_eq!(grid[(3, 4, 4)].x, 9.0);
        // (5,4,4) is restored too (obstacle at i-1); (6,4,4) is blurred:
        // x-field i^2 convolved: 25*w2 + 36*w1 + 49*w0 with symmetric kernel
        assert_eq!(grid[(5, 4, 4)].x, 25.0);
        let expect6 = 25.0 * gk.get(0, 2) + 36.0 * gk.get(0, 1) + 49.0 * gk.get(0, 0);
        assert!((grid[(6, 4, 4)].x - expect6).abs() < 1e-4, "{} vs {}", grid[(6, 4, 4)].x, expect6);
    }

    #[test] fn norms_and_spiral_exact() {
        let size = Vec3i::new(5, 5, 5);
        let mut x = VecGrid::mac_new(size, true);
        x.set_const(Vec3::new(3.0, 4.0, 0.0));
        let mut z = VecGrid::mac_new(size, true);
        z.set_const(Vec3::new(1.0, 1.0, 1.0));
        assert!((get_r_norm(&x, &z) - (14.0f32).sqrt()).abs() < 1e-6);
        let z_prev = {
            let mut g = VecGrid::mac_new(size, true);
            g.set_const(Vec3::new(2.0, 0.0, 0.0));
            g
        };
        assert!((get_s_norm(0.5, &z, &z_prev) - (0.75f32).sqrt()).abs() < 1e-6);
        let expect_pri = (3.0f32).sqrt() * 1e-3 + 1e-3 * 5.0;
        assert!((get_eps_pri(1e-3, 1e-3, &x, &z) - expect_pri).abs() < 1e-7);
        assert!((get_eps_dual(1e-3, 1e-3, &z) - ((3.0f32).sqrt() * 1e-3 + 1e-3 * (3.0f32).sqrt())).abs() < 1e-7);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let mut vel = VecGrid::mac_new(size, true);
        vel.set_const(Vec3::splat(9.0));
        get_spiral_velocity(&flags, &mut vel, 2.0, false);
        assert_eq!(vel[(4, 2, 0)], Vec3::new(0.0, 2.0, 18.0));
        assert_eq!(vel[(2, 4, 0)], Vec3::new(-2.0, 0.0, 18.0));
        assert_eq!(vel[(2, 2, 0)], Vec3::splat(18.0));
        assert_eq!(vel[(4, 2, 4)], Vec3::splat(18.0));
        let mut w = RealGrid::new(size, true);
        w.set_const(-1.0);
        set_gradient_y_weight(&mut w, 1, 3, 0.0, 2.0);
        assert_eq!(w[(2, 1, 2)], 0.0);
        assert_eq!(w[(2, 2, 2)], 1.0);
        assert_eq!(w[(2, 3, 2)], 2.0);
        assert_eq!(w[(2, 0, 2)], -1.0);
        assert_eq!(w[(2, 4, 2)], -1.0);
    }

    #[test] fn precompute_and_release_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        admm_precompute_separable(2);
        // invA
        let mut weight = RealGrid::new(size, true);
        weight.set_const(0.5);
        let mut inv_a = VecGrid::mac_new(size, true);
        precompute_inv_a(&mut inv_a, &weight, 1.0);
        assert!((inv_a[(4, 4, 4)].x - 1.0 / 1.5).abs() < 1e-7);
        weight.set_const(0.0);
        precompute_inv_a(&mut inv_a, &weight, 0.0);
        assert_eq!(inv_a[(4, 4, 4)], Vec3::splat(100.0));
        // Q interior: 2*blur^2(0.5) - sigma*0.5 with sigma=1
        let mut vel_t = VecGrid::mac_new(size, true);
        vel_t.set_const(Vec3::new(1.0, 0.0, 0.0));
        let mut vel_c = VecGrid::mac_new(size, true);
        vel_c.set_const(Vec3::new(0.5, 0.0, 0.0));
        let kernel = blur_kernel_global();
        let mut q = VecGrid::mac_new(size, true);
        precompute_q(&mut q, &flags, &vel_t, &vel_c, &kernel, 1.0);
        assert!((q[(4, 4, 4)].x - 0.5).abs() < 1e-5, "{}", q[(4, 4, 4)].x);
        // applyApproxInvM interior: v=1, invA=2 -> v_new=8... v = 2-8 = -6
        let mut v = VecGrid::mac_new(size, true);
        v.set_const(Vec3::new(1.0, 0.0, 0.0));
        let mut inv2 = VecGrid::mac_new(size, true);
        inv2.set_const(Vec3::splat(2.0));
        apply_approx_inv_m(&mut v, &flags, &inv2);
        assert!((v[(4, 4, 4)].x + 6.0).abs() < 1e-4, "{}", v[(4, 4, 4)].x);
        // release: blur asserts, then different radius allowed
        release_blur_precomp();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = VecGrid::mac_new(size, true);
            let k = RcMatrix::new();
            apply_separable_gaussian_blur(&mut g, &flags, &k);
        }));
        assert!(r.is_err());
        admm_precompute_separable(3);
        admm_precompute_separable(3);
    }

    #[test] fn pd_guiding_smoke() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            if i == 0 || j == 0 || k == 0 || i == 8 || j == 8 || k == 8 {
                flags.set(i, j, k, TYPE_OBSTACLE);
            }
        } } }
        release_blur_precomp();
        let mut vel = VecGrid::mac_new(size, true);
        let mut vel_t = VecGrid::mac_new(size, true);
        vel_t.set_const(Vec3::new(1.0, 0.0, 0.0));
        let mut pressure = RealGrid::new(size, true);
        let mut weight = RealGrid::new(size, true);
        weight.set_const(1.0);
        pd_fluid_guiding(&mut vel, &vel_t, &mut pressure, &flags, &weight, 2, 1.0, 1.0, 1.0, 1e-3, 1e-3, 5, None, None, None, None, 1e-4, 1.5, 1e-3, 1, false, None, 0.0).unwrap();
        assert!(vel.data().iter().all(|v| v.is_valid()));
        assert!(vel[(4, 4, 4)].x > 0.05, "{}", vel[(4, 4, 4)].x);
        assert!(pressure.data().iter().all(|v| v.is_finite()));
    }
}