//! Port of upstream source/plugin/waveletturbulence.cpp.
//! Deviations: noise evaluation takes (time, dx) explicitly (upstream
//! solver parent); interpolate kernels return Error on bad order
//! (upstream assertMsg); extrapolateSimpleFlags split into typed
//! Real/i32/Vec3 functions (upstream GridBase* type dispatch);
//! debugGridInfo-style prints dropped here (none in this file except
//! the extrapolate early-out debMsg, kept).

use crate::commonkernels::{curl_op, get_centered_kernel, get_component, grid_norm_kernel};
use crate::general::Error;
use crate::grid::{calc_grid_size_factor, cell_type::*, FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::noisefield::WaveletNoiseField;
use crate::vectorbase::{dot, norm, norm_square, Real, Vec3, Vec3i};

/// Upstream calcGridSizeFactorMod.
pub fn calc_grid_size_factor_mod(s1: Vec3i, s2_in: Vec3i, opt_size: Vec3i, scale: Vec3, offset: Vec3) -> (Vec3, Vec3) {
    let mut s2 = s2_in;
    for c in 0..3 {
        if opt_size[c] > 0 { s2[c] = opt_size[c]; }
    }
    let sf = calc_grid_size_factor(s1, s2);
    let source_factor = Vec3::new(sf.x / scale.x, sf.y / scale.y, sf.z / scale.z);
    let ret_off = -offset * source_factor + source_factor * 0.5;
    (source_factor, ret_off)
}

/// Upstream knInterpolateGridTempl kernel.
pub fn kn_interpolate_grid_templ<T: Clone + crate::interpol::CubicCell>(target: &mut Grid<T>, source: &Grid<T>, source_factor: Vec3, offset: Vec3, order_space: i32) -> Result<(), Error> {
    let (sx, sy, sz, is3) = (target.get_size_x(), target.get_size_y(), target.get_size_z(), target.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let mut pos = Vec3::new(i as Real, j as Real, k as Real) * source_factor + offset;
        if !source.is_3d() { pos.z = 0.0; }
        let v = source.get_interpolated_hi(pos, order_space)?;
        target.set(i, j, k, v);
    }
    Ok(())
}

/// Upstream interpolateGrid.
pub fn interpolate_grid(target: &mut RealGrid, source: &RealGrid, scale: Vec3, offset: Vec3, size: Vec3i, order_space: i32) -> Result<(), Error> {
    let (sf, off2) = calc_grid_size_factor_mod(source.get_size(), target.get_size(), size, scale, offset);
    kn_interpolate_grid_templ(target, source, sf, off2, order_space)
}

/// Upstream interpolateGridVec3.
pub fn interpolate_grid_vec3(target: &mut VecGrid, source: &VecGrid, scale: Vec3, offset: Vec3, size: Vec3i, order_space: i32) -> Result<(), Error> {
    let (sf, off2) = calc_grid_size_factor_mod(source.get_size(), target.get_size(), size, scale, offset);
    kn_interpolate_grid_templ(target, source, sf, off2, order_space)
}

/// Upstream KnInterpolateMACGrid kernel.
pub fn kn_interpolate_mac_grid(target: &mut VecGrid, source: &VecGrid, source_factor: Vec3, off: Vec3, order_space: i32) -> Result<(), Error> {
    let (sx, sy, sz, is3) = (target.get_size_x(), target.get_size_y(), target.get_size_z(), target.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let pos = Vec3::new(i as Real, j as Real, k as Real) * source_factor + off;
        let vx = source.get_interpolated_hi(pos - Vec3::new(0.5, 0.0, 0.0), order_space)?[0];
        let vy = source.get_interpolated_hi(pos - Vec3::new(0.0, 0.5, 0.0), order_space)?[1];
        let mut vz = 0.0f32;
        if source.is_3d() {
            vz = source.get_interpolated_hi(pos - Vec3::new(0.0, 0.0, 0.5), order_space)?[2];
        }
        target.set(i, j, k, Vec3::new(vx, vy, vz));
    }
    Ok(())
}

/// Upstream interpolateMACGrid.
pub fn interpolate_mac_grid(target: &mut VecGrid, source: &VecGrid, scale: Vec3, offset: Vec3, size: Vec3i, order_space: i32) -> Result<(), Error> {
    let (sf, off2) = calc_grid_size_factor_mod(source.get_size(), target.get_size(), size, scale, offset);
    kn_interpolate_mac_grid(target, source, sf, off2, order_space)
}

/// Upstream knApplySimpleNoiseVec3 kernel (time/dx explicit).
pub fn kn_apply_simple_noise_vec3(flags: &FlagGrid, target: &mut VecGrid, noise: &WaveletNoiseField, scale: Real, weight: Option<&RealGrid>, time: Real, dx: Real) {
    let (sx, sy, sz, is3) = (target.get_size_x(), target.get_size_y(), target.get_size_z(), target.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_fluid(i, j, k) { continue; }
        let factor = weight.map(|w| *w.get(i, j, k)).unwrap_or(1.0);
        let cell = target.get_mut(i, j, k);
        *cell += noise.evaluate_curl(Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5), time, dx) * scale * factor;
    }
}
/// Upstream applySimpleNoiseVec3.
pub fn apply_simple_noise_vec3(flags: &FlagGrid, target: &mut VecGrid, noise: &WaveletNoiseField, scale: Real, weight: Option<&RealGrid>, time: Real, dx: Real) {
    kn_apply_simple_noise_vec3(flags, target, noise, scale, weight, time, dx);
}

/// Upstream knApplySimpleNoiseReal kernel (time/dx explicit).
pub fn kn_apply_simple_noise_real(flags: &FlagGrid, target: &mut RealGrid, noise: &WaveletNoiseField, scale: Real, weight: Option<&RealGrid>, time: Real, dx: Real) {
    let (sx, sy, sz, is3) = (target.get_size_x(), target.get_size_y(), target.get_size_z(), target.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_fluid(i, j, k) { continue; }
        let factor = weight.map(|w| *w.get(i, j, k)).unwrap_or(1.0);
        let v = target.get(i, j, k) + noise.evaluate(Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5), 0, time, dx) * scale * factor;
        target.set(i, j, k, v);
    }
}
/// Upstream applySimpleNoiseReal.
pub fn apply_simple_noise_real(flags: &FlagGrid, target: &mut RealGrid, noise: &WaveletNoiseField, scale: Real, weight: Option<&RealGrid>, time: Real, dx: Real) {
    kn_apply_simple_noise_real(flags, target, noise, scale, weight, time, dx);
}

/// Upstream knApplyNoiseVec3 kernel (time/dx explicit).
#[allow(clippy::too_many_arguments)]
pub fn kn_apply_noise_vec3(flags: &FlagGrid, target: &mut VecGrid, noise: &WaveletNoiseField, scale: Real, scale_spatial: Real, weight: Option<&RealGrid>, uv: Option<&VecGrid>, uv_interpol: bool, source_factor: Vec3, time: Real, dx: Real) {
    let (sx, sy, sz, is3) = (target.get_size_x(), target.get_size_y(), target.get_size_z(), target.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_fluid(i, j, k) { continue; }
        let pos_i = Vec3::new(i as Real, j as Real, k as Real);
        let mut w = 1.0f32;
        if let Some(wg) = weight {
            w = if !uv_interpol { *wg.get(i, j, k) } else { wg.get_interpolated(pos_i * source_factor) };
        }
        let mut pos = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5);
        if let Some(uvg) = uv {
            if !uv_interpol {
                pos = *uvg.get(i, j, k);
            } else {
                pos = uvg.get_interpolated(pos_i * source_factor) / source_factor;
            }
        }
        pos *= scale_spatial;
        let cell = target.get_mut(i, j, k);
        *cell += noise.evaluate_curl(pos, time, dx) * scale * w;
    }
}

/// Upstream applyNoiseVec3 (time/dx explicit).
pub fn apply_noise_vec3(flags: &FlagGrid, target: &mut VecGrid, noise: &WaveletNoiseField, scale: Real, scale_spatial: Real, weight: Option<&RealGrid>, uv: Option<&VecGrid>, time: Real, dx: Real) {
    let mut uv_interpol = false;
    let mut source_factor = Vec3::splat(1.0);
    if let Some(uvg) = uv {
        uv_interpol = target.get_size() != uvg.get_size();
        source_factor = calc_grid_size_factor(uvg.get_size(), target.get_size());
    } else if let Some(wg) = weight {
        uv_interpol = target.get_size() != wg.get_size();
        source_factor = calc_grid_size_factor(wg.get_size(), target.get_size());
    }
    if uv.is_some() && weight.is_some() {
        assert_eq!(uv.unwrap().get_size(), weight.unwrap().get_size(), "UV and weight grid have to match!");
    }
    kn_apply_noise_vec3(flags, target, noise, scale, scale_spatial, weight, uv, uv_interpol, source_factor, time, dx);
}

/// Upstream KnApplyComputeEnergy kernel.
pub fn kn_apply_compute_energy(flags: &FlagGrid, vel: &VecGrid, energy: &mut RealGrid) {
    let (sx, sy, sz, is3) = (energy.get_size_x(), energy.get_size_y(), energy.get_size_z(), energy.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let mut e = 0.0f32;
        if flags.is_fluid(i, j, k) {
            let v = vel.get_centered(i, j, k);
            e = 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z);
        }
        energy.set(i, j, k, e);
    }
}
/// Upstream computeEnergy.
pub fn compute_energy(flags: &FlagGrid, vel: &VecGrid, energy: &mut RealGrid) {
    kn_apply_compute_energy(flags, vel, energy);
}

/// Upstream computeWaveletCoeffs.
pub fn compute_wavelet_coeffs(input: &mut RealGrid) {
    let (mut t1, mut t2) = (RealGrid::new(input.get_size(), input.is_3d()), RealGrid::new(input.get_size(), input.is_3d()));
    WaveletNoiseField::compute_coefficients(input, &mut t1, &mut t2);
}

/// Upstream computeVorticity.
pub fn compute_vorticity(vel: &VecGrid, vorticity: &mut VecGrid, norm: Option<&mut RealGrid>) {
    let mut vel_center = VecGrid::new(vel.get_size(), vel.is_3d());
    get_centered_kernel(&mut vel_center, vel);
    curl_op(&vel_center, vorticity);
    if let Some(n) = norm {
        grid_norm_kernel(n, vorticity);
    }
}

/// Upstream KnComputeStrainRateMag kernel (bnd=1).
pub fn kn_compute_strain_rate_mag(vel: &VecGrid, vel_center: &VecGrid, prod: &mut RealGrid) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let mut diag = Vec3::new(vel.get(i + 1, j, k).x, vel.get(i, j + 1, k).y, 0.0) - *vel.get(i, j, k);
        if is3 {
            diag.z += vel.get(i, j, k + 1).z;
        } else {
            diag.z = 0.0;
        }
        let ux = (*vel_center.get(i + 1, j, k) - *vel_center.get(i - 1, j, k)) * 0.5;
        let uy = (*vel_center.get(i, j + 1, k) - *vel_center.get(i, j - 1, k)) * 0.5;
        let mut uz = Vec3::ZERO;
        if is3 {
            uz = (*vel_center.get(i, j, k + 1) - *vel_center.get(i, j, k - 1)) * 0.5;
        }
        let s12 = 0.5 * (ux.y + uy.x);
        let s13 = 0.5 * (ux.z + uz.x);
        let s23 = 0.5 * (uy.z + uz.y);
        let s2 = diag.x * diag.x + diag.y * diag.y + diag.z * diag.z
            + 2.0 * s12 * s12 + 2.0 * s13 * s13 + 2.0 * s23 * s23;
        prod.set(i, j, k, s2);
    }
}
/// Upstream computeStrainRateMag.
pub fn compute_strain_rate_mag(vel: &VecGrid, mag: &mut RealGrid) {
    let mut vel_center = VecGrid::new(vel.get_size(), vel.is_3d());
    get_centered_kernel(&mut vel_center, vel);
    kn_compute_strain_rate_mag(vel, &vel_center, mag);
}

/// Values averaging over int counts for extrapolateSimpleFlagsHelper
/// (upstream T avgVal / nbs; int version truncates).
pub trait ExtrapVal: Clone + Default + std::ops::AddAssign {
    fn div_count(self, n: Real) -> Self;
}
impl ExtrapVal for Real {
    fn div_count(self, n: Real) -> Self { self / n }
}
impl ExtrapVal for Vec3 {
    fn div_count(self, n: Real) -> Self { self / n }
}
impl ExtrapVal for i32 {
    fn div_count(self, n: Real) -> Self { self / n as i32 }
}

fn extrapolate_simple_flags_impl<T: ExtrapVal>(flags: &FlagGrid, val: &mut Grid<T>, distance: i32, flag_from: i32, flag_to: i32) {
    let mut tmp = Grid::<i32>::new(flags.get_size(), flags.is_3d());
    let dim = if flags.is_3d() { 3 } else { 2 };
    let nb = [
        Vec3i::new(1, 0, 0), Vec3i::new(-1, 0, 0),
        Vec3i::new(0, 1, 0), Vec3i::new(0, -1, 0),
        Vec3i::new(0, 0, 1), Vec3i::new(0, 0, -1),
    ];
    tmp.clear();
    let mut found_target = false;
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if *flags.get(i, j, k) & flag_from != 0 {
            tmp.set(i, j, k, 1);
        }
        if !found_target && (*flags.get(i, j, k) & flag_to) != 0 { found_target = true; }
    }
    if !found_target {
        crate::deb_msg!(1, "No target cells found, skipping extrapolation");
        return;
    }
    for d in 1..1 + distance {
        for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
            if *tmp.get(i, j, k) != 0 { continue; }
            if *flags.get(i, j, k) & flag_to == 0 { continue; }
            let p = Vec3i::new(i, j, k);
            let mut nbs = 0i32;
            let mut avg_val = T::default();
            for n in 0..2 * dim {
                let q = p + nb[n as usize];
                if *tmp.get_pos(q) == d {
                    avg_val += val.get_pos(q).clone();
                    nbs += 1;
                }
            }
            if nbs > 0 {
                tmp.set(i, j, k, d + 1);
                let v = avg_val.div_count(nbs as Real);
                val.set(i, j, k, v);
            }
        }
    }
}

/// Upstream extrapolateSimpleFlagsHelper<Real> (typed dispatch).
pub fn extrapolate_simple_flags_real(flags: &FlagGrid, val: &mut RealGrid, distance: i32, flag_from: i32, flag_to: i32) {
    extrapolate_simple_flags_impl(flags, val, distance, flag_from, flag_to);
}
/// Upstream extrapolateSimpleFlagsHelper<int> (typed dispatch).
pub fn extrapolate_simple_flags_int(flags: &FlagGrid, val: &mut Grid<i32>, distance: i32, flag_from: i32, flag_to: i32) {
    extrapolate_simple_flags_impl(flags, val, distance, flag_from, flag_to);
}
/// Upstream extrapolateSimpleFlagsHelper<Vec3> (typed dispatch).
pub fn extrapolate_simple_flags_vec3(flags: &FlagGrid, val: &mut VecGrid, distance: i32, flag_from: i32, flag_to: i32) {
    extrapolate_simple_flags_impl(flags, val, distance, flag_from, flag_to);
}

/// Upstream getCurl.
pub fn get_curl(vel: &VecGrid, vort: &mut RealGrid, comp: i32) {
    let mut vel_center = VecGrid::new(vel.get_size(), vel.is_3d());
    get_centered_kernel(&mut vel_center, vel);
    let mut curl = VecGrid::new(vel.get_size(), vel.is_3d());
    curl_op(&vel_center, &mut curl);
    get_component(&curl, vort, comp);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::Grid;

    fn fluid_interior(size: Vec3i) -> FlagGrid {
        let mut f = FlagGrid::flag_new(size, true);
        f.set_const(TYPE_OBSTACLE);
        for k in 1..size.z - 1 { for j in 1..size.y - 1 { for i in 1..size.x - 1 {
            f.set(i, j, k, TYPE_FLUID);
        } } }
        f
    }

    #[test] fn interpolate_exact() {
        let (sf, off) = calc_grid_size_factor_mod(Vec3i::new(5, 5, 5), Vec3i::new(9, 9, 9), Vec3i::new(-1, -1, -1), Vec3::splat(1.0), Vec3::ZERO);
        assert!((sf.x - 5.0 / 9.0).abs() < 1e-7);
        assert!((off.x - 0.5 * 5.0 / 9.0).abs() < 1e-7);
        let size = Vec3i::new(7, 7, 7);
        let mut src = RealGrid::new(size, true);
        for k in 0..7 { for j in 0..7 { for i in 0..7 {
            src.set(i, j, k, i as Real * 3.0 + j as Real * 2.0 + k as Real);
        } } }
        let mut dst = RealGrid::new(size, true);
        interpolate_grid(&mut dst, &src, Vec3::splat(1.0), Vec3::ZERO, Vec3i::new(-1, -1, -1), 1).unwrap();
        assert_eq!(dst.data(), src.data());
        let src5 = {
            let mut g = RealGrid::new(Vec3i::new(5, 5, 5), true);
            for k in 0..5 { for j in 0..5 { for i in 0..5 { g.set(i, j, k, i as Real); } } }
            g
        };
        let mut dst9 = RealGrid::new(Vec3i::new(9, 9, 9), true);
        interpolate_grid(&mut dst9, &src5, Vec3::splat(1.0), Vec3::ZERO, Vec3i::new(-1, -1, -1), 1).unwrap();
        assert!((dst9[(4, 4, 4)] - 2.0).abs() < 1e-5, "{}", dst9[(4, 4, 4)]);
        assert!(interpolate_grid(&mut dst9, &src5, Vec3::splat(1.0), Vec3::ZERO, Vec3i::new(-1, -1, -1), 7).is_err());
        let mut mac_src = VecGrid::mac_new(Vec3i::new(5, 5, 5), true);
        mac_src.set_const(Vec3::new(1.0, 2.0, 3.0));
        let mut mac_dst = VecGrid::mac_new(Vec3i::new(9, 9, 9), true);
        interpolate_mac_grid(&mut mac_dst, &mac_src, Vec3::splat(1.0), Vec3::ZERO, Vec3i::new(-1, -1, -1), 1).unwrap();
        assert!(mac_dst.data().iter().all(|v| *v == Vec3::new(1.0, 2.0, 3.0)));
    }

    #[test] fn energy_strain_curl_exact() {
        let size = Vec3i::new(9, 9, 9);
        let flags = fluid_interior(size);
        let mut vel = VecGrid::mac_new(size, true);
        vel.set_const(Vec3::new(2.0, 0.0, 0.0));
        let mut energy = RealGrid::new(size, true);
        compute_energy(&flags, &vel, &mut energy);
        assert_eq!(energy[(4, 4, 4)], 2.0);
        assert_eq!(energy[(0, 0, 0)], 0.0);
        let mut vel2 = VecGrid::mac_new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            vel2.set(i, j, k, Vec3::new(i as Real, j as Real, k as Real));
        } } }
        let mut mag = RealGrid::new(size, true);
        compute_strain_rate_mag(&vel2, &mut mag);
        assert!((mag[(4, 4, 4)] - 3.0).abs() < 1e-5, "{}", mag[(4, 4, 4)]);
        let mut vel3 = VecGrid::mac_new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            vel3.set(i, j, k, Vec3::new(j as Real, 0.0, 0.0));
        } } }
        let mut vort = VecGrid::new(size, true);
        let mut norm_g = RealGrid::new(size, true);
        compute_vorticity(&vel3, &mut vort, Some(&mut norm_g));
        assert!(norm(vort[(4, 4, 4)] - Vec3::new(0.0, 0.0, -1.0)) < 1e-5, "{:?}", vort[(4, 4, 4)]);
        assert!((norm_g[(4, 4, 4)] - 1.0).abs() < 1e-5);
        let mut vort1 = RealGrid::new(size, true);
        get_curl(&vel3, &mut vort1, 2);
        assert!((vort1[(4, 4, 4)] + 1.0).abs() < 1e-5);
        let mut vort0 = RealGrid::new(size, true);
        get_curl(&vel3, &mut vort0, 0);
        assert!(vort0[(4, 4, 4)].abs() < 1e-6);
    }

    #[test] fn extrapolate_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            flags.set(i, j, k, if i < 4 { TYPE_FLUID } else { TYPE_OBSTACLE });
        } } }
        let mut val = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            if i < 4 { val.set(i, j, k, 2.0); }
        } } }
        extrapolate_simple_flags_real(&flags, &mut val, 2, TYPE_FLUID, TYPE_OBSTACLE);
        assert_eq!(val[(3, 4, 4)], 2.0);
        assert_eq!(val[(4, 4, 4)], 2.0);
        assert_eq!(val[(5, 4, 4)], 2.0);
        assert_eq!(val[(6, 4, 4)], 0.0);
        let mut valv = VecGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            if i < 4 { valv.set(i, j, k, Vec3::new(1.0, 2.0, 3.0)); }
        } } }
        extrapolate_simple_flags_vec3(&flags, &mut valv, 1, TYPE_FLUID, TYPE_OBSTACLE);
        assert_eq!(valv[(4, 4, 4)], Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(valv[(5, 4, 4)], Vec3::ZERO);
        let mut vali = Grid::<i32>::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            if i < 4 { vali.set(i, j, k, 7); }
        } } }
        extrapolate_simple_flags_int(&flags, &mut vali, 1, TYPE_FLUID, TYPE_OBSTACLE);
        assert_eq!(vali[(4, 4, 4)], 7);
        let mut flags_all = FlagGrid::flag_new(size, true);
        flags_all.set_const(TYPE_FLUID);
        let mut val2 = RealGrid::new(size, true);
        val2.set_const(5.0);
        extrapolate_simple_flags_real(&flags_all, &mut val2, 2, TYPE_FLUID, TYPE_OBSTACLE);
        assert!(val2.data().iter().all(|v| *v == 5.0));
    }

    #[test] fn noise_application() {
        let size = Vec3i::new(9, 9, 9);
        let flags = fluid_interior(size);
        let noise = WaveletNoiseField::new(size, true, 42, false);
        let dx = 1.0 / 9.0;
        let mut target = RealGrid::new(size, true);
        target.set_const(1.0);
        apply_simple_noise_real(&flags, &mut target, &noise, 1.0, None, 0.0, dx);
        assert_eq!(target[(0, 0, 0)], 1.0);
        assert!(target.data().iter().all(|v| v.is_finite()));
        assert!(target[(4, 4, 4)] != 1.0);
        let mut target2 = RealGrid::new(size, true);
        target2.set_const(1.0);
        let mut w = RealGrid::new(size, true);
        apply_simple_noise_real(&flags, &mut target2, &noise, 1.0, Some(&w), 0.0, dx);
        assert_eq!(target2[(4, 4, 4)], 1.0);
        let mut uv = VecGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            uv.set(i, j, k, Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5));
        } } }
        let mut tv = VecGrid::mac_new(size, true);
        apply_noise_vec3(&flags, &mut tv, &noise, 1.0, 1.0, None, Some(&uv), 0.0, dx);
        assert_eq!(tv[(0, 0, 0)], Vec3::ZERO);
        assert!(tv.data().iter().all(|v| v.is_valid()));
        let wsmall = RealGrid::new(Vec3i::new(5, 5, 5), true);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut t = VecGrid::new(size, true);
            apply_noise_vec3(&flags, &mut t, &noise, 1.0, 1.0, Some(&wsmall), Some(&uv), 0.0, dx);
        }));
        assert!(r.is_err());
        let mut coeff_in = RealGrid::new(size, true);
        coeff_in.set_const(1.0);
        compute_wavelet_coeffs(&mut coeff_in);
        assert!(coeff_in.data().iter().all(|v| v.is_finite()));
    }
}
