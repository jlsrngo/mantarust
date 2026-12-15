//! Port of upstream source/plugin/kepsilon.cpp.
//! Deviations: dt explicit (upstream solver parent); FillInBoundary is
//! a local Vec3 helper (upstream commonkernels.h kernel, sequential).

use crate::commonkernels::{get_centered_kernel, get_component, laplace_op, set_component};
use crate::general::clamp as scalar_clamp;
use crate::grid::{FlagGrid, RealGrid, VecGrid};
use crate::kernel;
use crate::vectorbase::{Real, Vec3};

/// Upstream keCmu.
pub const KE_CMU: Real = 0.09;
/// Upstream keC1.
pub const KE_C1: Real = 1.44;
/// Upstream keC2.
pub const KE_C2: Real = 1.92;
/// Upstream keS1.
pub const KE_S1: Real = 1.0;
/// Upstream keS2.
pub const KE_S2: Real = 1.3;
/// Upstream keU0.
pub const KE_U0: Real = 1.0;
/// Upstream keImin.
pub const KE_IMIN: Real = 2e-3;
/// Upstream keImax.
pub const KE_IMAX: Real = 1.0;
/// Upstream keNuMin.
pub const KE_NU_MIN: Real = 1e-3;
/// Upstream keNuMax.
pub const KE_NU_MAX: Real = 5.0;

fn min_k() -> Real { 1.5 * KE_U0 * KE_U0 * KE_IMIN * KE_IMIN }
fn max_k() -> Real { 1.5 * KE_U0 * KE_U0 * KE_IMAX * KE_IMAX }

/// Upstream KnTurbulenceClamp kernel (idx).
pub fn kn_turbulence_clamp(kgrid: &mut RealGrid, egrid: &mut RealGrid, min_k: Real, max_k: Real, min_nu: Real, max_nu: Real) {
    for idx in 0..kgrid.len() {
        let mut eps = egrid.data()[idx];
        let ke = scalar_clamp(kgrid.data()[idx], min_k, max_k);
        let nu = KE_CMU * ke * ke / eps;
        if nu > max_nu {
            eps = KE_CMU * ke * ke / max_nu;
        }
        if nu < min_nu {
            eps = KE_CMU * ke * ke / min_nu;
        }
        kgrid.data_mut()[idx] = ke;
        egrid.data_mut()[idx] = eps;
    }
}

/// Upstream FillInBoundary kernel for Vec3 grids (commonkernels.h).
pub fn fill_in_boundary_vec3(grid: &mut VecGrid) {
    let (sx, sy, sz, is3) = (grid.get_size_x(), grid.get_size_y(), grid.get_size_z(), grid.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if i == 0 { let v = *grid.get(i + 1, j, k); grid.set(i, j, k, v); }
        if j == 0 { let v = *grid.get(i, j + 1, k); grid.set(i, j, k, v); }
        if k == 0 && is3 { let v = *grid.get(i, j, k + 1); grid.set(i, j, k, v); }
        if i == sx - 1 { let v = *grid.get(i - 1, j, k); grid.set(i, j, k, v); }
        if j == sy - 1 { let v = *grid.get(i, j - 1, k); grid.set(i, j, k, v); }
        if k == sz - 1 && is3 { let v = *grid.get(i, j, k - 1); grid.set(i, j, k, v); }
    }
}

/// Upstream KnComputeProduction kernel (bnd=1).
pub fn kn_compute_production(vel: &VecGrid, vel_center: &VecGrid, ke: &RealGrid, eps: &RealGrid, prod: &mut RealGrid, nu_t: &mut RealGrid, strain: Option<&mut RealGrid>, pscale: Real) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    let mut strain = strain;
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let cur_eps = *eps.get(i, j, k);
        if cur_eps > 0.0 {
            let kv = *ke.get(i, j, k);
            let cur_nu = KE_CMU * kv * kv / cur_eps;
            let diag = Vec3::new(vel.get(i + 1, j, k).x, vel.get(i, j + 1, k).y, vel.get(i, j, k + 1).z) - *vel.get(i, j, k);
            let ux = (*vel_center.get(i + 1, j, k) - *vel_center.get(i - 1, j, k)) * 0.5;
            let uy = (*vel_center.get(i, j + 1, k) - *vel_center.get(i, j - 1, k)) * 0.5;
            let uz = (*vel_center.get(i, j, k + 1) - *vel_center.get(i, j, k - 1)) * 0.5;
            let s12 = 0.5 * (ux.y + uy.x);
            let s13 = 0.5 * (ux.z + uz.x);
            let s23 = 0.5 * (uy.z + uz.y);
            let s2 = diag.x * diag.x + diag.y * diag.y + diag.z * diag.z
                + 2.0 * s12 * s12 + 2.0 * s13 * s13 + 2.0 * s23 * s23;
            prod.set(i, j, k, 2.0 * cur_nu * s2 * pscale);
            nu_t.set(i, j, k, cur_nu);
            if let Some(s) = strain.as_deref_mut() { s.set(i, j, k, s2.sqrt()); }
        } else {
            prod.set(i, j, k, 0.0);
            nu_t.set(i, j, k, 0.0);
            if let Some(s) = strain.as_deref_mut() { s.set(i, j, k, 0.0); }
        }
    }
}

/// Upstream KEpsilonComputeProduction.
pub fn kepsilon_compute_production(vel: &VecGrid, k: &mut RealGrid, eps: &mut RealGrid, prod: &mut RealGrid, nu_t: &mut RealGrid, strain: Option<&mut RealGrid>, pscale: Real) {
    let mut vcenter = VecGrid::new(k.get_size(), k.is_3d());
    get_centered_kernel(&mut vcenter, vel);
    fill_in_boundary_vec3(&mut vcenter);
    kn_turbulence_clamp(k, eps, min_k(), max_k(), KE_NU_MIN, KE_NU_MAX);
    kn_compute_production(vel, &vcenter, k, eps, prod, nu_t, strain, pscale);
}

/// Upstream KnAddTurbulenceSource kernel (idx).
pub fn kn_add_turbulence_source(kgrid: &mut RealGrid, egrid: &mut RealGrid, pgrid: &RealGrid, dt: Real) {
    for idx in 0..kgrid.len() {
        let eps = egrid.data()[idx];
        let prod = pgrid.data()[idx];
        let mut ke = kgrid.data()[idx];
        if ke <= 0.0 { ke = 1e-3; }
        let new_k = ke + dt * (prod - eps);
        let mut new_eps = eps + dt * (prod * KE_C1 - eps * KE_C2) * (eps / ke);
        if new_eps <= 0.0 { new_eps = 1e-4; }
        kgrid.data_mut()[idx] = new_k;
        egrid.data_mut()[idx] = new_eps;
    }
}

/// Upstream KEpsilonSources (dt explicit).
pub fn kepsilon_sources(k: &mut RealGrid, eps: &mut RealGrid, prod: &RealGrid, dt: Real) {
    kn_add_turbulence_source(k, eps, prod, dt);
    kn_turbulence_clamp(k, eps, min_k(), max_k(), KE_NU_MIN, KE_NU_MAX);
}

/// Upstream KEpsilonBcs.
pub fn kepsilon_bcs(flags: &FlagGrid, k: &mut RealGrid, eps: &mut RealGrid, intensity: Real, nu: Real, fill_area: bool) {
    let vk = 1.5 * KE_U0 * KE_U0 * intensity * intensity;
    let ve = KE_CMU * vk * vk / nu;
    for idx in 0..k.len() {
        if fill_area || flags.is_obstacle_idx(idx as crate::general::IndexInt) {
            k.data_mut()[idx] = vk;
            eps.data_mut()[idx] = ve;
        }
    }
}

/// Upstream ApplyGradDiff.
pub fn apply_grad_diff(grid: &RealGrid, res: &mut RealGrid, nu: &RealGrid, dt: Real, sigma: Real) {
    laplace_op(res, grid);
    res.mult(nu);
    res.mult_const(dt / sigma);
}

/// Upstream KEpsilonGradientDiffusion (dt explicit).
pub fn kepsilon_gradient_diffusion(k: &mut RealGrid, eps: &mut RealGrid, nu_t: &RealGrid, sigma_u: Real, vel: Option<&mut VecGrid>, dt: Real) {
    let mut res = RealGrid::new(k.get_size(), k.is_3d());
    apply_grad_diff(k, &mut res, nu_t, dt, KE_S1);
    k.add(&res);
    apply_grad_diff(eps, &mut res, nu_t, dt, KE_S2);
    eps.add(&res);
    if let Some(vel_g) = vel {
        let mut vc = RealGrid::new(k.get_size(), k.is_3d());
        for c in 0..3 {
            get_component(vel_g, &mut vc, c);
            apply_grad_diff(&vc, &mut res, nu_t, dt, sigma_u);
            vc.add(&res);
            set_component(vel_g, &vc, c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    use crate::vectorbase::Vec3i;

    fn linear_vel(size: Vec3i) -> VecGrid {
        let mut vel = VecGrid::mac_new(size, true);
        for k in 0..size.z { for j in 0..size.y { for i in 0..size.x {
            vel.set(i, j, k, Vec3::new(i as Real, j as Real, k as Real));
        } } }
        vel
    }

    #[test] fn clamp_exact() {
        let size = Vec3i::new(3, 3, 3);
        let mut k = RealGrid::new(size, true);
        let mut e = RealGrid::new(size, true);
        k.set_const(100.0);
        e.set_const(1.0);
        kn_turbulence_clamp(&mut k, &mut e, min_k(), max_k(), KE_NU_MIN, KE_NU_MAX);
        assert_eq!(k[(1, 1, 1)], 1.5);
        assert_eq!(e[(1, 1, 1)], 1.0);
        k.set_const(0.1);
        e.set_const(10000.0);
        kn_turbulence_clamp(&mut k, &mut e, min_k(), max_k(), KE_NU_MIN, KE_NU_MAX);
        assert!((e[(1, 1, 1)] - 0.9).abs() < 1e-6, "{}", e[(1, 1, 1)]);
    }

    #[test] fn production_exact() {
        let size = Vec3i::new(9, 9, 9);
        let vel = linear_vel(size);
        let mut vc = VecGrid::new(size, true);
        get_centered_kernel(&mut vc, &vel);
        let mut ke = RealGrid::new(size, true);
        ke.set_const(1.0);
        let mut eps = RealGrid::new(size, true);
        eps.set_const(1.0);
        let (mut prod, mut nu_t, mut strain) = (RealGrid::new(size, true), RealGrid::new(size, true), RealGrid::new(size, true));
        kn_compute_production(&vel, &vc, &ke, &eps, &mut prod, &mut nu_t, Some(&mut strain), 1.0);
        assert!((prod[(4, 4, 4)] - 0.54).abs() < 1e-6, "{}", prod[(4, 4, 4)]);
        assert!((nu_t[(4, 4, 4)] - 0.09).abs() < 1e-7);
        assert!((strain[(4, 4, 4)] - 3.0f32.sqrt()).abs() < 1e-6);
        // eps == 0 branch
        eps.set_const(0.0);
        kn_compute_production(&vel, &vc, &ke, &eps, &mut prod, &mut nu_t, Some(&mut strain), 1.0);
        assert_eq!(prod[(4, 4, 4)], 0.0);
        assert_eq!(nu_t[(4, 4, 4)], 0.0);
        assert_eq!(strain[(4, 4, 4)], 0.0);
        // wrapper (clamp is a no-op for these values)
        eps.set_const(1.0);
        let (mut prod2, mut nu2) = (RealGrid::new(size, true), RealGrid::new(size, true));
        kepsilon_compute_production(&vel, &mut ke, &mut eps, &mut prod2, &mut nu2, None, 1.0);
        assert!((prod2[(4, 4, 4)] - 0.54).abs() < 1e-6);
    }

    #[test] fn sources_exact() {
        let size = Vec3i::new(3, 3, 3);
        let (mut k, mut e, mut p) = (RealGrid::new(size, true), RealGrid::new(size, true), RealGrid::new(size, true));
        k.set_const(1.0);
        e.set_const(2.0);
        p.set_const(3.0);
        kn_add_turbulence_source(&mut k, &mut e, &p, 0.1);
        assert!((k[(1, 1, 1)] - 1.1).abs() < 1e-6);
        assert!((e[(1, 1, 1)] - 2.096).abs() < 1e-6, "{}", e[(1, 1, 1)]);
        // ke<=0 pre-clamp and newEps<=0 clamp
        k.set_const(0.0);
        e.set_const(1.0);
        p.set_const(1.0);
        kn_add_turbulence_source(&mut k, &mut e, &p, 1.0);
        assert!((k[(1, 1, 1)] - 0.001).abs() < 1e-7);
        assert_eq!(e[(1, 1, 1)], 1e-4);
        // wrapper incl. clamp
        k.set_const(1.0);
        e.set_const(2.0);
        p.set_const(3.0);
        kepsilon_sources(&mut k, &mut e, &p, 0.1);
        assert!((k[(1, 1, 1)] - 1.1).abs() < 1e-6);
        assert!((e[(1, 1, 1)] - 2.096).abs() < 1e-6);
    }

    #[test] fn bcs_and_diffusion_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        flags.set(4, 4, 4, TYPE_OBSTACLE);
        let (mut k, mut e) = (RealGrid::new(size, true), RealGrid::new(size, true));
        kepsilon_bcs(&flags, &mut k, &mut e, 0.1, 0.09, false);
        assert!((k[(4, 4, 4)] - 0.015).abs() < 1e-9);
        assert!((e[(4, 4, 4)] - 0.000225).abs() < 1e-10, "{}", e[(4, 4, 4)]);
        assert_eq!(k[(3, 4, 4)], 0.0);
        kepsilon_bcs(&flags, &mut k, &mut e, 0.1, 0.09, true);
        assert!((k[(3, 4, 4)] - 0.015).abs() < 1e-9);
        // gradient diffusion on k = x^2: laplace = 2, res = 2*0.5*0.1/1 = 0.1
        let mut kk = RealGrid::new(size, true);
        for kk_k in 0..9 { for j in 0..9 { for i in 0..9 {
            kk.set(i, j, kk_k, (i * i) as Real);
        } } }
        let mut ee = RealGrid::new(size, true);
        ee.set_const(1.0);
        let mut nu_t = RealGrid::new(size, true);
        nu_t.set_const(0.5);
        let mut vel = Some(linear_vel(size));
        kepsilon_gradient_diffusion(&mut kk, &mut ee, &nu_t, 4.0, vel.as_mut(), 0.1);
        assert!((kk[(4, 4, 4)] - 16.1).abs() < 1e-5, "{}", kk[(4, 4, 4)]);
        assert_eq!(ee.data(), vec![1.0; 729]);
        let v = vel.unwrap();
        assert_eq!(v[(4, 4, 4)], Vec3::new(4.0, 4.0, 4.0));
    }
}