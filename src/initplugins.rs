//! Port of upstream source/plugin/initplugins.cpp.
//! Noise evaluation takes (time, dx) explicitly; shape/mesh levelsets
//! are sized from the target grid (upstream uses the solver grid).

use crate::general::{clamp as scalar_clamp, Error};
use crate::grid::{cell_type::*, FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::levelset::levelset_new;
use crate::mesh::Mesh;
use crate::noisefield::WaveletNoiseField;
use crate::particle::{BasicParticleSystem, ParticleDataImpl};
use crate::shapes::{compute_levelset, Shape};
use crate::simpleimage::{project_img, SimpleImage};
use crate::vectorbase::{norm, normalize, Real, Vec3, Vec3i};

/// Upstream KnApplyNoiseInfl kernel.
pub fn kn_apply_noise_infl(flags: &FlagGrid, density: &mut RealGrid, noise: &WaveletNoiseField, sdf: &RealGrid, scale: Real, sigma: Real, time: Real, dx: Real) {
    let (sx, sy, sz, is3) = (density.get_size_x(), density.get_size_y(), density.get_size_z(), density.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_fluid(i, j, k) || *sdf.get(i, j, k) > sigma { continue; }
        let factor = scalar_clamp(1.0 - 0.5 / sigma * (sdf.get(i, j, k) + sigma), 0.0, 1.0);
        let target = noise.evaluate(Vec3::new(i as Real, j as Real, k as Real), 0, time, dx) * scale * factor;
        if *density.get(i, j, k) < target {
            density.set(i, j, k, target);
        }
    }
}

/// Upstream densityInflow(shape, ...).
pub fn density_inflow(shape: &dyn Shape, flags: &FlagGrid, density: &mut RealGrid, noise: &WaveletNoiseField, scale: Real, sigma: Real, time: Real, dx: Real) {
    let sdf = compute_levelset(shape, density.get_size(), density.is_3d());
    kn_apply_noise_infl(flags, density, noise, &sdf, scale, sigma, time, dx);
}

/// Upstream addNoise.
pub fn add_noise(flags: &FlagGrid, density: &mut RealGrid, noise: &WaveletNoiseField, sdf: Option<&RealGrid>, scale: Real, time: Real, dx: Real) {
    let (sx, sy, sz, is3) = (density.get_size_x(), density.get_size_y(), density.get_size_z(), density.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_fluid(i, j, k) { continue; }
        if let Some(s) = sdf { if *s.get(i, j, k) > 0.0 { continue; } }
        let v = density.get(i, j, k) + noise.evaluate(Vec3::new(i as Real, j as Real, k as Real), 0, time, dx) * scale;
        density.set(i, j, k, v);
    }
}

/// Upstream setNoisePdata (Real).
pub fn set_noise_pdata(parts: &BasicParticleSystem, pd: &mut ParticleDataImpl<Real>, noise: &WaveletNoiseField, scale: Real, time: Real, dx: Real) {
    for i in 0..parts.size() as usize {
        pd.data[i] = noise.evaluate(parts.get_pos(i as i64), 0, time, dx) * scale;
    }
}
/// Upstream setNoisePdataVec3.
pub fn set_noise_pdata_vec3(parts: &BasicParticleSystem, pd: &mut ParticleDataImpl<Vec3>, noise: &WaveletNoiseField, scale: Real, time: Real, dx: Real) {
    for i in 0..parts.size() as usize {
        pd.data[i] = noise.evaluate_vec(parts.get_pos(i as i64), 0, time, dx) * scale;
    }
}
/// Upstream setNoisePdataInt.
pub fn set_noise_pdata_int(parts: &BasicParticleSystem, pd: &mut ParticleDataImpl<i32>, noise: &WaveletNoiseField, scale: Real, time: Real, dx: Real) {
    for i in 0..parts.size() as usize {
        pd.data[i] = (noise.evaluate(parts.get_pos(i as i64), 0, time, dx) * scale) as i32;
    }
}

fn obstacle_heaviside(flags: &FlagGrid) -> RealGrid {
    let mut levelset = levelset_new(flags.get_size(), flags.is_3d());
    for idx in 0..levelset.len() {
        levelset.data_mut()[idx] = if flags.is_obstacle_idx(idx as crate::general::IndexInt) { -0.5 } else { 0.5 };
    }
    levelset.reinit_marching(flags, 6.0, None, true, false, TYPE_RESERVED);
    levelset
}

/// Upstream obstacleLevelset(flags).
pub fn obstacle_levelset(flags: &FlagGrid) -> RealGrid {
    obstacle_heaviside(flags)
}

/// Upstream obstacleGradient(flags).
pub fn obstacle_gradient(flags: &FlagGrid) -> VecGrid {
    let mut levelset = obstacle_heaviside(flags);
    let mut gradient = VecGrid::new(flags.get_size(), flags.is_3d());
    crate::commonkernels::gradient_op(&mut gradient, &levelset);
    for idx in 0..levelset.len() {
        let mut grad = gradient.data()[idx];
        let s = normalize(&mut grad);
        if s <= 0.1 || levelset.data()[idx] >= 0.0 { grad = Vec3::ZERO; }
        gradient.data_mut()[idx] = grad * levelset.data()[idx];
    }
    gradient
}

/// Upstream KnApplyEmission kernel.
pub fn kn_apply_emission(flags: &FlagGrid, target: &mut RealGrid, source: &RealGrid, emission_texture: Option<&RealGrid>, is_absolute: bool, ty: i32) {
    let (sx, sy, sz, is3) = (target.get_size_x(), target.get_size_y(), target.get_size_z(), target.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let is_inflow = ty & TYPE_INFLOW != 0 && flags.is_inflow(i, j, k);
        let is_outflow = ty & TYPE_OUTFLOW != 0 && flags.is_outflow(i, j, k);
        if (ty != 0 && !is_inflow && !is_outflow) && emission_texture.map(|t| *t.get(i, j, k) == 0.0).unwrap_or(false) {
            continue;
        }
        if is_absolute {
            let v = *source.get(i, j, k);
            target.set(i, j, k, v);
        } else {
            let v = target.get(i, j, k) + source.get(i, j, k);
            target.set(i, j, k, v);
        }
    }
}
/// Upstream applyEmission wrapper.
pub fn apply_emission(flags: &FlagGrid, target: &mut RealGrid, source: &RealGrid, emission_texture: Option<&RealGrid>, is_absolute: bool, ty: i32) {
    kn_apply_emission(flags, target, source, emission_texture, is_absolute, ty);
}

/// Upstream densityInflowMeshNoise.
pub fn density_inflow_mesh_noise(flags: &FlagGrid, density: &mut RealGrid, noise: &WaveletNoiseField, mesh: &Mesh, parent_size: Vec3i, scale: Real, sigma: Real, time: Real, dx: Real) {
    let mut sdf = levelset_new(density.get_size(), density.is_3d());
    mesh.compute_levelset(&mut sdf, 1.0, -1.0, parent_size);
    kn_apply_noise_infl(flags, density, noise, &sdf, scale, sigma, time, dx);
}

/// Upstream densityInflowMesh.
pub fn density_inflow_mesh(flags: &FlagGrid, density: &mut RealGrid, mesh: &Mesh, parent_size: Vec3i, value: Real, cutoff: Real, sigma: Real) {
    let mut sdf = levelset_new(density.get_size(), density.is_3d());
    mesh.compute_levelset(&mut sdf, 2.0, cutoff, parent_size);
    let (sx, sy, sz, is3) = (density.get_size_x(), density.get_size_y(), density.get_size_z(), density.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_fluid(i, j, k) || *sdf.get(i, j, k) > sigma { continue; }
        density.set(i, j, k, value);
    }
}

/// Upstream resetInObstacle.
#[allow(clippy::too_many_arguments)]
pub fn reset_in_obstacle(flags: &FlagGrid, vel: &mut VecGrid, density: Option<&mut RealGrid>, heat: Option<&mut RealGrid>, fuel: Option<&mut RealGrid>, flame: Option<&mut RealGrid>, red: Option<&mut RealGrid>, green: Option<&mut RealGrid>, blue: Option<&mut RealGrid>, reset_value: Real) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    let (mut density, mut heat, mut fuel, mut flame, mut red, mut green, mut blue) = (density, heat, fuel, flame, red, green, blue);
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_obstacle(i, j, k) { continue; }
        vel.set(i, j, k, Vec3::splat(reset_value));
        if let Some(d) = density.as_deref_mut() { d.set(i, j, k, reset_value); }
        if let Some(h) = heat.as_deref_mut() { h.set(i, j, k, reset_value); }
        if fuel.is_some() {
            if let Some(f) = fuel.as_deref_mut() { f.set(i, j, k, reset_value); }
            if let Some(fl) = flame.as_deref_mut() { fl.set(i, j, k, reset_value); }
        }
        if red.is_some() {
            if let Some(r) = red.as_deref_mut() { r.set(i, j, k, reset_value); }
            if let Some(g) = green.as_deref_mut() { g.set(i, j, k, reset_value); }
            if let Some(b) = blue.as_deref_mut() { b.set(i, j, k, reset_value); }
        }
    }
}

/// Upstream checkSymmetry(a, err, symmetrize, axis, bound).
pub fn check_symmetry(a: &mut RealGrid, err: Option<&mut RealGrid>, symmetrize: bool, axis: usize, bound: i32) {
    let c = axis;
    let s = a.get_size()[c];
    let (sx, sy, sz, is3) = (a.get_size_x(), a.get_size_y(), a.get_size_z(), a.is_3d());
    let mut err = err;
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let idx = [i, j, k];
        let mut mdx = [i, j, k];
        mdx[c] = s - 1 - idx[c];
        if bound > 0 && (!a.is_in_bounds_bnd(Vec3i::new(i, j, k), bound) || !a.is_in_bounds_bnd(Vec3i::new(mdx[0], mdx[1], mdx[2]), bound)) { continue; }
        if let Some(e) = err.as_deref_mut() {
            e.set(i, j, k, (*a.get(i, j, k) - *a.get(mdx[0], mdx[1], mdx[2])).abs());
        }
        if symmetrize && idx[c] < s / 2 {
            let v = *a.get(mdx[0], mdx[1], mdx[2]);
            a.set(i, j, k, v);
        }
    }
}

/// Upstream checkSymmetryVec3(a, err, symmetrize, axis, bound, disable).
pub fn check_symmetry_vec3(a: &mut VecGrid, err: Option<&mut RealGrid>, symmetrize: bool, axis: usize, bound: i32, disable: i32) {
    let mut err = err;
    if let Some(e) = err.as_deref_mut() { e.set_const(0.0); }
    let c = axis;
    let o1 = (c + 1) % 3;
    let o2 = (c + 2) % 3;
    let (sx, sy, sz, is3) = (a.get_size_x(), a.get_size_y(), a.get_size_z(), a.is_3d());
    let size_arr = [sx, sy, sz];
    if disable & 1 == 0 {
        let s = size_arr[c] + 1;
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            let idx = [i, j, k];
            let mut mdx = [i, j, k];
            mdx[c] = s - 1 - idx[c];
            if mdx[c] >= size_arr[c] { continue; }
            if bound > 0 && (!a.is_in_bounds_bnd(Vec3i::new(i, j, k), bound) || !a.is_in_bounds_bnd(Vec3i::new(mdx[0], mdx[1], mdx[2]), bound)) { continue; }
            if mdx[c] == idx[c] {
                if let Some(e) = err.as_deref_mut() {
                    let v = e.get(i, j, k) + a.get(i, j, k)[c].abs();
                    e.set(i, j, k, v);
                }
                if symmetrize { a.get_mut(i, j, k)[c] = 0.0; }
                continue;
            }
            if let Some(e) = err.as_deref_mut() {
                let v = e.get(i, j, k) + (a.get(i, j, k)[c] - (-a.get(mdx[0], mdx[1], mdx[2])[c])).abs();
                e.set(i, j, k, v);
            }
            if symmetrize && idx[c] < s / 2 {
                let v = -a.get(mdx[0], mdx[1], mdx[2])[c];
                a.get_mut(i, j, k)[c] = v;
            }
        }
    }
    for (bit, comp) in [(2i32, o1), (4i32, o2)] {
        if disable & bit != 0 { continue; }
        let s = size_arr[c];
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            let idx = [i, j, k];
            let mut mdx = [i, j, k];
            mdx[c] = s - 1 - idx[c];
            if bound > 0 && (!a.is_in_bounds_bnd(Vec3i::new(i, j, k), bound) || !a.is_in_bounds_bnd(Vec3i::new(mdx[0], mdx[1], mdx[2]), bound)) { continue; }
            if let Some(e) = err.as_deref_mut() {
                let v = e.get(i, j, k) + (a.get(i, j, k)[comp] - a.get(mdx[0], mdx[1], mdx[2])[comp]).abs();
                e.set(i, j, k, v);
            }
            if symmetrize && idx[c] < s / 2 {
                let v = a.get(mdx[0], mdx[1], mdx[2])[comp];
                a.get_mut(i, j, k)[comp] = v;
            }
        }
    }
}

/// Upstream projectPpmFull(val, name, shadeMode, scale).
pub fn project_ppm_full(val: &RealGrid, name: &str, shade_mode: i32, scale: Real) -> Result<(), Error> {
    let mut img = SimpleImage::new();
    project_img(&mut img, val, shade_mode, scale);
    img.write_ppm(name)
}

/// Upstream addTestParts(parts, num).
pub fn add_test_parts(parts: &mut BasicParticleSystem, num: i32) {
    for _ in 0..num {
        parts.add_buffered(Vec3::ZERO, 0);
    }
    parts.do_compress();
    parts.insert_buffered_particles();
}

/// Upstream pdataMaxDiff (typed versions; trait-object dispatch deferred).
pub fn pdata_max_diff_real(a: &ParticleDataImpl<Real>, b: &ParticleDataImpl<Real>) -> Result<Real, Error> {
    if a.data.len() != b.data.len() {
        return Err(Error::new("pdataMaxDiff problem - different pdata sizes!"));
    }
    Ok(a.data.iter().zip(b.data.iter()).map(|(x, y)| (*x - *y).abs()).fold(0.0f32, f32::max))
}
pub fn pdata_max_diff_int(a: &ParticleDataImpl<i32>, b: &ParticleDataImpl<i32>) -> Result<Real, Error> {
    if a.data.len() != b.data.len() {
        return Err(Error::new("pdataMaxDiff problem - different pdata sizes!"));
    }
    Ok(a.data.iter().zip(b.data.iter()).map(|(x, y)| (*x as f64 - *y as f64).abs() as Real).fold(0.0f32, f32::max))
}
pub fn pdata_max_diff_vec3(a: &ParticleDataImpl<Vec3>, b: &ParticleDataImpl<Vec3>) -> Result<Real, Error> {
    if a.data.len() != b.data.len() {
        return Err(Error::new("pdataMaxDiff problem - different pdata sizes!"));
    }
    let mut m = 0f64;
    for (x, y) in a.data.iter().zip(b.data.iter()) {
        let d = x.to_array().iter().zip(y.to_array().iter()).map(|(u, v)| (*u as f64 - *v as f64).abs()).sum::<f64>();
        m = m.max(d);
    }
    Ok(m as Real)
}

/// Upstream calcCenterOfMass(density).
pub fn calc_center_of_mass(density: &RealGrid) -> Vec3 {
    let mut p = Vec3::ZERO;
    let mut w = 0.0f32;
    let (sx, sy, sz, is3) = (density.get_size_x(), density.get_size_y(), density.get_size_z(), density.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let d = *density.get(i, j, k);
        p += Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5) * d;
        w += d;
    }
    if w > 1e-6 { p /= w; }
    p
}

fn calc_fraction(phi1_in: Real, phi2_in: Real, frac_threshold: Real) -> Real {
    let (mut phi1, mut phi2) = (phi1_in, phi2_in);
    if phi1 > 0.0 && phi2 > 0.0 { return 1.0; }
    if phi1 < 0.0 && phi2 < 0.0 { return 0.0; }
    if phi2 < phi1 { std::mem::swap(&mut phi1, &mut phi2); }
    let denom = phi1 - phi2;
    if denom > -1e-04 { return 0.5; }
    let mut frac = 1.0 - phi1 / denom;
    if frac < frac_threshold { frac = 0.0; }
    frac.min(1.0)
}

/// Upstream KnUpdateFractions kernel (bnd=1; max-z test uses j upstream bug, kept).
pub fn kn_update_fractions(flags: &FlagGrid, phi_obs: &RealGrid, fractions: &mut VecGrid, boundary_width: i32, frac_threshold: Real) {
    let (sx, sy, sz, is3) = (fractions.get_size_x(), fractions.get_size_y(), fractions.get_size_z(), fractions.is_3d());
    let w = boundary_width;
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let cell = fractions.get_mut(i, j, k);
        cell.x = calc_fraction(*phi_obs.get(i, j, k), *phi_obs.get(i - 1, j, k), frac_threshold);
        cell.y = calc_fraction(*phi_obs.get(i, j, k), *phi_obs.get(i, j - 1, k), frac_threshold);
        if phi_obs.is_3d() {
            cell.z = calc_fraction(*phi_obs.get(i, j, k), *phi_obs.get(i, j, k - 1), frac_threshold);
        }
        if *phi_obs.get(i, j, k) < 0.0 { continue; }
        let set_all = |fr: &mut VecGrid, ii: i32, jj: i32, kk: i32| {
            let c = fr.get_mut(ii, jj, kk);
            c.x = 1.0; c.y = 1.0;
            if is3 { c.z = 1.0; }
        };
        if i <= w + 1 {
            if flags.is_inflow(i - 1, j, k) || flags.is_outflow(i - 1, j, k) || flags.is_open(i - 1, j, k) {
                set_all(fractions, i, j, k);
            }
        }
        if i >= sx - w - 2 {
            if flags.is_inflow(i + 1, j, k) || flags.is_outflow(i + 1, j, k) || flags.is_open(i + 1, j, k) {
                set_all(fractions, i + 1, j, k);
            }
        }
        if j <= w + 1 {
            if flags.is_inflow(i, j - 1, k) || flags.is_outflow(i, j - 1, k) || flags.is_open(i, j - 1, k) {
                set_all(fractions, i, j, k);
            }
        }
        if j >= sy - w - 2 {
            if flags.is_inflow(i, j + 1, k) || flags.is_outflow(i, j + 1, k) || flags.is_open(i, j + 1, k) {
                set_all(fractions, i, j + 1, k);
            }
        }
        if is3 {
            if k <= w + 1 {
                if flags.is_inflow(i, j, k - 1) || flags.is_outflow(i, j, k - 1) || flags.is_open(i, j, k - 1) {
                    set_all(fractions, i, j, k);
                }
            }
            if j >= sz - w - 2 {
                if flags.is_inflow(i, j, k + 1) || flags.is_outflow(i, j, k + 1) || flags.is_open(i, j, k + 1) {
                    set_all(fractions, i, j, k + 1);
                }
            }
        }
    }
}

/// Upstream updateFractions.
pub fn update_fractions(flags: &FlagGrid, phi_obs: &RealGrid, fractions: &mut VecGrid, boundary_width: i32, frac_threshold: Real) {
    fractions.set_const(Vec3::ZERO);
    kn_update_fractions(flags, phi_obs, fractions, boundary_width, frac_threshold);
}

/// Upstream KnUpdateFlagsObs kernel (bnd=boundaryWidth).
pub fn kn_update_flags_obs(flags: &mut FlagGrid, fractions: Option<&VecGrid>, phi_obs: &RealGrid, phi_out: Option<&RealGrid>, phi_in: Option<&RealGrid>, boundary_width: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, boundary_width) {
        let mut is_obs = false;
        if let Some(fr) = fractions {
            let mut f = fr.get(i, j, k).x + fr.get(i + 1, j, k).x + fr.get(i, j, k).y + fr.get(i, j + 1, k).y;
            if flags.is_3d() { f += fr.get(i, j, k).z + fr.get(i, j, k + 1).z; }
            if f == 0.0 { is_obs = true; }
        } else if *phi_obs.get(i, j, k) < 0.0 {
            is_obs = true;
        }
        let is_outflow = phi_out.map(|p| *p.get(i, j, k) < 0.0).unwrap_or(false);
        let is_inflow = phi_in.map(|p| *p.get(i, j, k) < 0.0).unwrap_or(false);
        let v = if is_obs { TYPE_OBSTACLE } else if is_inflow { TYPE_FLUID | TYPE_INFLOW } else if is_outflow { TYPE_EMPTY | TYPE_OUTFLOW } else { TYPE_EMPTY };
        *flags.get_mut(i, j, k) = v;
    }
}

/// Upstream setObstacleFlags.
pub fn set_obstacle_flags(flags: &mut FlagGrid, phi_obs: &RealGrid, fractions: Option<&VecGrid>, phi_out: Option<&RealGrid>, phi_in: Option<&RealGrid>, boundary_width: i32) {
    kn_update_flags_obs(flags, fractions, phi_obs, phi_out, phi_in, boundary_width);
}

/// Upstream initVortexVelocity(phiObs, vel, center, radius).
pub fn init_vortex_velocity(phi_obs: &RealGrid, vel: &mut VecGrid, center: Vec3, radius: Real) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if *phi_obs.get(i, j, k) < -1.0 { continue; }
        let cell = vel.get_mut(i, j, k);
        let mut dx = i as Real - center.x;
        dx = if dx >= 0.0 { dx - 0.5 } else { dx + 0.5 };
        let dy = j as Real - center.y;
        let r = (dx * dx + dy * dy).sqrt();
        let alpha = dy.atan2(dx);
        cell.x = -alpha.sin() * (r / radius);
        let dx2 = i as Real - center.x;
        let mut dy2 = j as Real - center.y;
        dy2 = if dy2 >= 0.0 { dy2 - 0.5 } else { dy2 + 0.5 };
        let r2 = (dx2 * dx2 + dy2 * dy2).sqrt();
        let alpha2 = dy2.atan2(dx2);
        cell.y = alpha2.cos() * (r2 / radius);
    }
}

/// Upstream GaussianKernelCreator.
#[derive(Debug, Clone)]
pub struct GaussianKernelCreator {
    pub sigma: f32,
    pub dim: i32,
    pub mat_1d: Vec<Real>,
}
impl GaussianKernelCreator {
    pub fn new() -> Self { Self { sigma: 0.0, dim: 0, mat_1d: Vec::new() } }
    pub fn with_sigma(sigma: f32, dim: i32) -> Self {
        let mut g = Self::new();
        g.set_gaussian_sigma(sigma, dim);
        g
    }
    pub fn get_weight_at_dis(&self, disx: f32, disy: f32) -> Real {
        let m = 1.0 / ((2.0 * core::f32::consts::PI).sqrt() * self.sigma);
        m * (-(disx * disx + disy * disy) / (2.0 * self.sigma * self.sigma)).exp()
    }
    pub fn get_weight_at_dis3(&self, disx: f32, disy: f32, disz: f32) -> Real {
        let m = 1.0 / ((2.0 * core::f32::consts::PI).sqrt() * self.sigma);
        m * (-(disx * disx + disy * disy + disz * disz) / (2.0 * self.sigma * self.sigma)).exp()
    }
    pub fn set_gaussian_sigma(&mut self, sigma: f32, dim: i32) {
        self.sigma = sigma;
        self.dim = if dim < 3 { (2.0 * 3.0 * sigma + 1.0) as i32 } else { dim };
        if self.dim < 3 { self.dim = 3; }
        if self.dim % 2 == 0 { self.dim += 1; }
        let s2 = self.sigma * self.sigma;
        let c = self.dim / 2;
        let m = 1.0 / ((2.0 * core::f32::consts::PI).sqrt() * self.sigma);
        self.mat_1d = vec![0.0; self.dim as usize];
        for i in 0..(self.dim + 1) / 2 {
            let v = m * (-(i * i) as f32 / (2.0 * s2)).exp();
            self.mat_1d[(c + i) as usize] = v;
            self.mat_1d[(c - i) as usize] = v;
        }
    }
    pub fn get_1d_kernel_value(&self, off: i32) -> Real {
        assert!(off >= 0 && off < self.dim, "off exceeded boundary in Gaussian Kernel 1D!");
        self.mat_1d[off as usize]
    }
}
impl Default for GaussianKernelCreator { fn default() -> Self { Self::new() } }

fn convolve_offset<T: Clone + Default + std::ops::Add<Output = T> + std::ops::Mul<Real, Output = T>>(origin: &Grid<T>, gk: &GaussianKernelCreator, pos: Vec3, cdir: i32) -> T {
    let step = match cdir { 1 => Vec3::new(0.0, 1.0, 0.0), 2 => Vec3::new(0.0, 0.0, 1.0), _ => Vec3::new(1.0, 0.0, 0.0) };
    let mut result = T::default();
    for i in 0..gk.dim {
        let p = pos - step * (i - gk.dim / 2) as Real;
        let cur = Vec3i::new(p.x as i32, p.y as i32, p.z as i32);
        let w = gk.get_1d_kernel_value(i);
        if origin.is_in_bounds(cur) {
            result = result + origin.get_pos(cur).clone() * w;
        } else {
            let fit = Vec3i::new(
                cur.x.clamp(0, origin.get_size_x() - 1),
                cur.y.clamp(0, origin.get_size_y() - 1),
                cur.z.clamp(0, origin.get_size_z() - 1));
            result = result + origin.get_pos(fit).clone() * w;
        }
    }
    result
}
/// Upstream knBlurGrid kernel.
pub fn kn_blur_grid<T: Clone + Default + std::ops::Add<Output = T> + std::ops::Mul<Real, Output = T>>(origin: &Grid<T>, target: &mut Grid<T>, gk: &GaussianKernelCreator, cdir: i32) {
    let (sx, sy, sz, is3) = (origin.get_size_x(), origin.get_size_y(), origin.get_size_z(), origin.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let v = convolve_offset(origin, gk, Vec3::new(i as Real, j as Real, k as Real), cdir);
        target.set(i, j, k, v);
    }
}
/// Upstream blurGrid<T> (returns kernel dim).
pub fn blur_grid<T: Clone + Default + std::ops::Add<Output = T> + std::ops::Mul<Real, Output = T> + crate::grid::GridCellType>(origin: &Grid<T>, target: &mut Grid<T>, sigma: f32) -> i32 {
    let gk = GaussianKernelCreator::with_sigma(sigma, 0);
    let mut tmp = Grid::new(origin.get_size(), origin.is_3d());
    kn_blur_grid(origin, &mut tmp, &gk, 0);
    kn_blur_grid(&tmp.clone(), target, &gk, 1);
    if target.is_3d() {
        tmp.copy_from(target, true).unwrap();
        kn_blur_grid(&tmp.clone(), target, &gk, 2);
    }
    gk.dim
}
/// Upstream blurRealGrid.
pub fn blur_real_grid(origin: &RealGrid, target: &mut RealGrid, sigma: f32) -> i32 {
    blur_grid(origin, target, sigma)
}
fn kn_blur_mac(gk: &GaussianKernelCreator, origin: &VecGrid, target: &mut VecGrid, cdir: i32) {
    let (sx, sy, sz, is3) = (origin.get_size_x(), origin.get_size_y(), origin.get_size_z(), origin.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let v = convolve_offset(origin, gk, Vec3::new(i as Real, j as Real, k as Real), cdir);
        target.set(i, j, k, v);
    }
}
/// Upstream blurMacGrid.
pub fn blur_mac_grid(origin: &VecGrid, target: &mut VecGrid, sigma: f32) -> i32 {
    let gk = GaussianKernelCreator::with_sigma(sigma, 0);
    let mut tmp = VecGrid::mac_new(origin.get_size(), origin.is_3d());
    kn_blur_mac(&gk, origin, &mut tmp, 0);
    kn_blur_mac(&gk, &tmp.clone(), target, 1);
    if target.is_3d() {
        tmp.copy_from(target, true).unwrap();
        kn_blur_mac(&gk, &tmp.clone(), target, 2);
    }
    gk.dim
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    use crate::noisefield::WaveletNoiseField;
    use crate::shapes::BoxShape;
    #[test] fn noise_inflow_and_pdata() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let noise = WaveletNoiseField::new(size, true, 42, false);
        let mut dens = RealGrid::new(size, true);
        let b = BoxShape::from_p0_p1(Vec3::new(3.0, 3.0, 3.0), Vec3::new(6.0, 6.0, 6.0));
        density_inflow(&b, &flags, &mut dens, &noise, 1.0, 1.0, 0.0, 1.0 / 9.0);
        assert!(dens.data().iter().all(|v| v.is_finite()));
        add_noise(&flags, &mut dens, &noise, None, 0.5, 0.0, 1.0 / 9.0);
        let mut parts = BasicParticleSystem::basic_new();
        parts.add_particle(Vec3::new(4.5, 4.5, 4.5));
        let mut pd = crate::particle::PdataReal::from_data(vec![0.0]);
        set_noise_pdata(&parts, &mut pd, &noise, 2.0, 0.0, 1.0 / 9.0);
        assert!(pd.data[0].is_finite());
        assert_eq!(pdata_max_diff_real(&pd, &pd).unwrap(), 0.0);
        add_test_parts(&mut parts, 3);
        assert_eq!(parts.size(), 4);
    }
    #[test] fn obstacle_and_fractions() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY);
        for kk in 3..6 { for jj in 3..6 { for ii in 3..6 { flags.set(ii, jj, kk, TYPE_OBSTACLE); } } }
        flags.set(2, 4, 4, TYPE_FLUID);
        let phi = obstacle_levelset(&flags);
        assert!(phi[(4, 4, 4)] < 0.0, "{}", phi[(4, 4, 4)]);
        let grad = obstacle_gradient(&flags);
        assert!(grad.data().iter().all(|v| v.is_valid()));
        let mut fractions = VecGrid::mac_new(size, true);
        update_fractions(&flags, &phi, &mut fractions, 0, 0.01);
        assert_eq!(fractions[(4, 4, 4)], Vec3::ZERO);
        set_obstacle_flags(&mut flags, &phi, Some(&fractions), None, None, 1);
        assert!(flags.is_obstacle(4, 4, 4));
    }
    #[test] fn symmetry_emission_blur() {
        let size = Vec3i::new(9, 9, 9);
        let mut a = RealGrid::new(size, true);
        a.set(1, 4, 4, 5.0);
        let mut err = RealGrid::new(size, true);
        check_symmetry(&mut a, Some(&mut err), true, 0, 0);
        assert!(err[(1, 4, 4)] > 0.0);
        assert_eq!(a[(1, 4, 4)], 0.0);
        let flags = FlagGrid::flag_new(size, true);
        let mut target = RealGrid::new(size, true);
        let mut source = RealGrid::new(size, true);
        source.set_const(2.0);
        apply_emission(&flags, &mut target, &source, None, true, 0);
        assert_eq!(target[(4, 4, 4)], 2.0);
        let mut src = RealGrid::new(size, true);
        src.set_const(1.5);
        let mut dst = RealGrid::new(size, true);
        let dim = blur_real_grid(&src, &mut dst, 1.0);
        assert_eq!(dim, 7);
        assert!((dst[(4, 4, 4)] - 1.5).abs() < 0.3, "{}", dst[(4, 4, 4)]);
        let mut mac_t = VecGrid::mac_new(size, true);
        mac_t.set_const(Vec3::new(1.0, 2.0, 3.0));
        let mut mac_o = VecGrid::mac_new(size, true);
        blur_mac_grid(&mac_t, &mut mac_o, 1.0);
        assert!((mac_o[(4, 4, 4)].x - 1.0).abs() < 0.3);
        let cm = calc_center_of_mass(&src);
        assert!((cm.x - 4.5).abs() < 1e-4);
        let mut vel = VecGrid::mac_new(size, true);
        init_vortex_velocity(&src, &mut vel, Vec3::new(4.5, 4.5, 0.0), 2.0);
        assert!(vel.data().iter().all(|v| v.is_valid()));
    }
}