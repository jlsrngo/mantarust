//! Port of upstream source/plugin/surfaceturbulence.cpp.
//! Deviations: upstream namespace globals (params, accel grids, temps,
//! frameCount) become SurfaceTurbulenceState fields; chrono prints
//! dropped; neighbor queries guard against stale accel indices
//! (upstream reads out-of-bounds there); debugCheckParts returns Err
//! instead of exit(1); pdata vectors grown on demand (upstream relies
//! on registered pdata auto-resize). computeSurfaceWaveNormal keeps
//! the upstream vx/vy (not t1/t2) bug.

use crate::general::{clamp as scalar_clamp, Error};
use crate::grid::FlagGrid;
use crate::particle::{BasicParticleSystem, ParticleDataImpl, PDELETE, PNEW};
use crate::vectorbase::{cross, dot, norm, norm_square, normalize, Real, Vec3, Vec3i};
use std::cell::RefCell;

fn normalized(mut v: Vec3) -> Vec3 { normalize(&mut v); v }
fn ensure_len<T: Default>(pd: &mut ParticleDataImpl<T>, idx: usize) {
    while pd.data.len() <= idx { pd.data.push(T::default()); }
}

/// Upstream struct SurfaceTurbulenceParameters.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceTurbulenceParams {
    pub res: i32,
    pub outer_radius: Real,
    pub surface_density: i32,
    pub nb_surface_maintenance_iterations: i32,
    pub dt: Real,
    pub wave_speed: Real,
    pub wave_damping: Real,
    pub wave_seed_frequency: Real,
    pub wave_max_amplitude: Real,
    pub wave_max_frequency: Real,
    pub wave_max_seeding_amplitude: Real,
    pub wave_seeding_curvature_threshold_region_center: Real,
    pub wave_seeding_curvature_threshold_region_radius: Real,
    pub wave_seed_step_size_ratio_of_max: Real,
    pub inner_radius: Real,
    pub mean_fine_distance: Real,
    pub constraint_a: Real,
    pub normal_radius: Real,
    pub tangent_radius: Real,
    pub bnd_xm: Real, pub bnd_xp: Real, pub bnd_ym: Real, pub bnd_yp: Real, pub bnd_zm: Real, pub bnd_zp: Real,
}
impl Default for SurfaceTurbulenceParams {
    fn default() -> Self {
        Self {
            res: 0, outer_radius: 1.0, surface_density: 20, nb_surface_maintenance_iterations: 4,
            dt: 0.005, wave_speed: 16.0, wave_damping: 0.0, wave_seed_frequency: 4.0,
            wave_max_amplitude: 0.25, wave_max_frequency: 800.0, wave_max_seeding_amplitude: 0.5,
            wave_seeding_curvature_threshold_region_center: 0.025,
            wave_seeding_curvature_threshold_region_radius: 0.01,
            wave_seed_step_size_ratio_of_max: 0.05,
            inner_radius: 0.5, mean_fine_distance: 0.0, constraint_a: 0.0,
            normal_radius: 0.0, tangent_radius: 0.0,
            bnd_xm: 2.0, bnd_xp: 0.0, bnd_ym: 2.0, bnd_yp: 0.0, bnd_zm: 2.0, bnd_zp: 0.0,
        }
    }
}

/// Upstream struct ParticleAccelGrid.
#[derive(Clone)]
pub struct ParticleAccelGrid {
    pub res: i32,
    pub indices: Vec<Vec<i32>>,
}
impl ParticleAccelGrid {
    pub fn new() -> Self { Self { res: 0, indices: Vec::new() } }
    pub fn init(&mut self, in_res: i32) {
        self.res = in_res;
        self.indices = vec![Vec::new(); (in_res.max(0).pow(3)) as usize];
    }
    fn cell_of(&self, domain_res: i32, pos: Vec3) -> (i32, i32, i32) {
        let r = self.res;
        let cl = |v: Real| -> i32 {
            let f = (v / domain_res as Real * r as Real).floor() as i32;
            f.clamp(0, r - 1)
        };
        (cl(pos.x), cl(pos.y), cl(pos.z))
    }
    fn flat(&self, i: i32, j: i32, k: i32) -> usize {
        ((i * self.res + j) * self.res + k) as usize
    }
    pub fn fill_with_basic(&mut self, particles: &BasicParticleSystem, domain_res: i32) {
        for cell in self.indices.iter_mut() { cell.clear(); }
        for id in 0..particles.size() {
            let (i, j, k) = self.cell_of(domain_res, particles.get_pos(id));
            let f = self.flat(i, j, k);
            if f < self.indices.len() { self.indices[f].push(id as i32); }
        }
    }
    pub fn fill_with_vec3(&mut self, particles: &ParticleDataImpl<Vec3>, domain_res: i32) {
        for cell in self.indices.iter_mut() { cell.clear(); }
        for (id, pos) in particles.data.iter().enumerate() {
            let (i, j, k) = self.cell_of(domain_res, *pos);
            let f = self.flat(i, j, k);
            if f < self.indices.len() { self.indices[f].push(id as i32); }
        }
    }
}
impl Default for ParticleAccelGrid { fn default() -> Self { Self::new() } }

/// Neighbor ids in accel cells overlapping [center-radius, center+radius]
/// (upstream LOOP_NEIGHBORS_BEGIN ranges, in i/j/k ascending order).
pub fn neighbor_ids(accel: &ParticleAccelGrid, domain_res: i32, center: Vec3, radius: Real) -> Vec<i32> {
    let mut out = Vec::new();
    if accel.res <= 0 { return out; }
    let range = |v: Real| -> (i32, i32) {
        let lo = ((v - radius) / domain_res as Real * accel.res as Real).floor() as i32;
        let hi = ((v + radius) / domain_res as Real * accel.res as Real).floor() as i32;
        (lo.clamp(0, accel.res - 1), hi.clamp(0, accel.res - 1))
    };
    let (min_i, max_i) = range(center.x);
    let (min_j, max_j) = range(center.y);
    let (min_k, max_k) = range(center.z);
    for i in min_i..=max_i {
        for j in min_j..=max_j {
            for k in min_k..=max_k {
                let f = accel.flat(i, j, k);
                if f < accel.indices.len() {
                    out.extend_from_slice(&accel.indices[f]);
                }
            }
        }
    }
    out
}

/// Upstream LOOP_GHOSTS_POS_BEGIN expansion.
pub fn ghost_positions(p: &SurfaceTurbulenceParams, pos: Vec3, radius: Real) -> Vec<Vec3> {
    let mut out = Vec::new();
    let mut flag = -1i32;
    while flag < 6 {
        if flag < 0 && pos.x - p.bnd_xm <= radius {
            flag = 0;
            out.push(Vec3::new(2.0 * p.bnd_xm - pos.x, pos.y, pos.z));
        } else if flag < 1 && p.bnd_xp - pos.x <= radius {
            flag = 1;
            out.push(Vec3::new(2.0 * p.bnd_xp - pos.x, pos.y, pos.z));
        } else if flag < 2 && pos.y - p.bnd_ym <= radius {
            flag = 2;
            out.push(Vec3::new(pos.x, 2.0 * p.bnd_ym - pos.y, pos.z));
        } else if flag < 3 && p.bnd_yp - pos.y <= radius {
            flag = 3;
            out.push(Vec3::new(pos.x, 2.0 * p.bnd_yp - pos.y, pos.z));
        } else if flag < 4 && pos.z - p.bnd_zm <= radius {
            flag = 4;
            out.push(Vec3::new(pos.x, pos.y, 2.0 * p.bnd_zm - pos.z));
        } else if flag < 5 && p.bnd_zp - pos.z <= radius {
            flag = 5;
            out.push(Vec3::new(pos.x, pos.y, 2.0 * p.bnd_zp - pos.z));
        } else {
            flag = 6;
            out.push(pos);
        }
    }
    out
}

/// Upstream LOOP_GHOSTS_POS_NORMAL_BEGIN expansion.
pub fn ghost_positions_normals(p: &SurfaceTurbulenceParams, pos: Vec3, normal: Vec3, radius: Real) -> Vec<(Vec3, Vec3)> {
    let mut out = Vec::new();
    let mut flag = -1i32;
    while flag < 6 {
        if flag < 0 && pos.x - p.bnd_xm <= radius {
            flag = 0;
            out.push((Vec3::new(2.0 * p.bnd_xm - pos.x, pos.y, pos.z), Vec3::new(-normal.x, normal.y, normal.z)));
        } else if flag < 1 && p.bnd_xp - pos.x <= radius {
            flag = 1;
            out.push((Vec3::new(2.0 * p.bnd_xp - pos.x, pos.y, pos.z), Vec3::new(-normal.x, normal.y, normal.z)));
        } else if flag < 2 && pos.y - p.bnd_ym <= radius {
            flag = 2;
            out.push((Vec3::new(pos.x, 2.0 * p.bnd_ym - pos.y, pos.z), Vec3::new(normal.x, -normal.y, normal.z)));
        } else if flag < 3 && p.bnd_yp - pos.y <= radius {
            flag = 3;
            out.push((Vec3::new(pos.x, 2.0 * p.bnd_yp - pos.y, pos.z), Vec3::new(normal.x, -normal.y, normal.z)));
        } else if flag < 4 && pos.z - p.bnd_zm <= radius {
            flag = 4;
            out.push((Vec3::new(pos.x, pos.y, 2.0 * p.bnd_zm - pos.z), Vec3::new(normal.x, normal.y, -normal.z)));
        } else if flag < 5 && p.bnd_zp - pos.z <= radius {
            flag = 5;
            out.push((Vec3::new(pos.x, pos.y, 2.0 * p.bnd_zp - pos.z), Vec3::new(normal.x, normal.y, -normal.z)));
        } else {
            flag = 6;
            out.push((pos, normal));
        }
    }
    out
}

/// Upstream triangularWeight.
pub fn triangular_weight(distance: Real, radius: Real) -> Real { 1.0 - distance / radius }
/// Upstream exponentialWeight.
pub fn exponential_weight(distance: Real, radius: Real, falloff: Real) -> Real {
    if distance > radius { return 0.0; }
    let tmp = distance / radius;
    (-falloff * tmp * tmp).exp()
}
/// Upstream weightKernelAdvection.
pub fn weight_kernel_advection(p: &SurfaceTurbulenceParams, distance: Real) -> Real {
    if distance > 2.0 * p.outer_radius { 0.0 } else { triangular_weight(distance, 2.0 * p.outer_radius) }
}
/// Upstream weightKernelCoarseDensity.
pub fn weight_kernel_coarse_density(p: &SurfaceTurbulenceParams, distance: Real) -> Real {
    exponential_weight(distance, p.outer_radius, 2.0)
}
/// Upstream weightSurfaceNormal.
pub fn weight_surface_normal(p: &SurfaceTurbulenceParams, distance: Real) -> Real {
    if distance > p.normal_radius { 0.0 } else { triangular_weight(distance, p.normal_radius) }
}
/// Upstream weightSurfaceTangent.
pub fn weight_surface_tangent(p: &SurfaceTurbulenceParams, distance: Real) -> Real {
    if distance > p.tangent_radius { 0.0 } else { triangular_weight(distance, p.tangent_radius) }
}

/// Upstream isInDomain.
pub fn is_in_domain(p: &SurfaceTurbulenceParams, pos: Vec3) -> bool {
    p.bnd_xm <= pos.x && pos.x <= p.bnd_xp && p.bnd_ym <= pos.y && pos.y <= p.bnd_yp && p.bnd_zm <= pos.z && pos.z <= p.bnd_zp
}

/// Upstream smoothstep.
pub fn smoothstep(edge_left: Real, edge_right: Real, val: Real) -> Real {
    let x = scalar_clamp((val - edge_left) / (edge_right - edge_left), 0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Upstream globals bundled into one state.
#[derive(Clone)]
pub struct SurfaceTurbulenceState {
    pub params: SurfaceTurbulenceParams,
    pub accel_coarse: ParticleAccelGrid,
    pub accel_surface: ParticleAccelGrid,
    pub temp_surface_vec3: Vec<Vec3>,
    pub temp_surface_float: Vec<Real>,
    pub frame_count: i32,
}
impl Default for SurfaceTurbulenceState {
    fn default() -> Self {
        Self { params: SurfaceTurbulenceParams::default(), accel_coarse: ParticleAccelGrid::new(), accel_surface: ParticleAccelGrid::new(), temp_surface_vec3: Vec::new(), temp_surface_float: Vec::new(), frame_count: 0 }
    }
}
impl SurfaceTurbulenceState {
    pub fn new() -> Self { Self::default() }
    pub fn update_accel_coarse(&mut self, coarse: &BasicParticleSystem) {
        let dr = self.params.res;
        self.accel_coarse.fill_with_basic(coarse, dr);
    }
    pub fn update_accel_coarse_prev(&mut self, prev: &ParticleDataImpl<Vec3>) {
        let dr = self.params.res;
        self.accel_coarse.fill_with_vec3(prev, dr);
    }
    pub fn update_accel_surface(&mut self, surf: &BasicParticleSystem) {
        let dr = self.params.res;
        self.accel_surface.fill_with_basic(surf, dr);
    }
    fn has_neighbor(&self, accel: &ParticleAccelGrid, parts: &BasicParticleSystem, pos: Vec3, radius: Real) -> bool {
        for idn in neighbor_ids(accel, self.params.res, pos, radius) {
            if idn >= 0 && (idn as i64) < parts.size() && parts.is_active(idn as i64) && norm(parts.get_pos(idn as i64) - pos) <= radius {
                return true;
            }
        }
        false
    }
    fn has_neighbor_other_than_itself(&self, accel: &ParticleAccelGrid, surf: &BasicParticleSystem, idx: i32, radius: Real) -> bool {
        let pos = surf.get_pos(idx as i64);
        for idn in neighbor_ids(accel, self.params.res, pos, radius) {
            if idn != idx && idn >= 0 && (idn as i64) < surf.size() && surf.is_active(idn as i64) && norm(surf.get_pos(idn as i64) - pos) <= radius {
                return true;
            }
        }
        false
    }
}

/// Upstream initFines.
pub fn init_fines(state: &SurfaceTurbulenceState, coarse: &BasicParticleSystem, surf: &mut BasicParticleSystem, flags: &FlagGrid) {
    let p = &state.params;
    let discretization = (core::f32::consts::PI * (p.outer_radius + p.inner_radius) / p.mean_fine_distance) as u32;
    let dtheta = 2.0 * p.mean_fine_distance / (p.outer_radius + p.inner_radius);
    let outer_radius2 = p.outer_radius * p.outer_radius;
    surf.clear();
    for idx in 0..coarse.size() {
        if coarse.is_active(idx) {
            let mut near_surface = false;
            let pos = coarse.get_pos(idx);
            for i in -1..2 {
                for j in -1..2 {
                    for k in -1..2 {
                        if !flags.is_fluid((pos.x as i32) + i, (pos.y as i32) + j, (pos.z as i32) + k) {
                            near_surface = true;
                        }
                    }
                }
            }
            if near_surface {
                for i in 0..=discretization / 2 {
                    let discretization2 = (2.0 * core::f32::consts::PI * (i as Real * dtheta).sin() / dtheta).floor() + 1.0;
                    let mut phi = 0.0f32;
                    while phi < 2.0 * core::f32::consts::PI {
                        let theta = i as Real * dtheta;
                        let normal = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
                        let position = pos + normal * p.outer_radius;
                        let mut valid = true;
                        for idn in neighbor_ids(&state.accel_coarse, p.res, position, 2.0 * p.outer_radius) {
                            if idn as i64 != idx && idn >= 0 && (idn as i64) < coarse.size() && coarse.is_active(idn as i64)
                                && norm_square(position - coarse.get_pos(idn as i64)) < outer_radius2 {
                                valid = false;
                                break;
                            }
                        }
                        if valid {
                            surf.add_particle(position);
                        }
                        phi += 2.0 * core::f32::consts::PI / discretization2;
                    }
                }
            }
        }
    }
}

/// Upstream advectSurfacePoints kernel (pts).
pub fn advect_surface_points(state: &SurfaceTurbulenceState, surf: &mut BasicParticleSystem, coarse: &BasicParticleSystem, prev_pos: &ParticleDataImpl<Vec3>) {
    let p = &state.params;
    for idx in 0..surf.size() {
        if surf.is_active(idx) {
            let mut avg_displacement = Vec3::ZERO;
            let mut total_weight = 0.0f32;
            let pos = surf.get_pos(idx);
            for idn in neighbor_ids(&state.accel_coarse, p.res, pos, 2.0 * p.outer_radius) {
                let idn_u = idn as usize;
                if idn < 0 || idn_u >= prev_pos.data.len() || idn_u >= coarse.size() as usize { continue; }
                let status = coarse.get_status(idn as i64);
                if (status & PNEW) == 0 && (status & PDELETE) == 0 {
                    let disp = coarse.get_pos(idn as i64) - prev_pos.data[idn_u];
                    let distance = norm(prev_pos.data[idn_u] - pos);
                    let w = weight_kernel_advection(p, distance);
                    avg_displacement += disp * w;
                    total_weight += w;
                }
            }
            if total_weight != 0.0 {
                avg_displacement /= total_weight;
            }
            surf.set_pos(idx, pos + avg_displacement);
        }
    }
}

/// Upstream computeConstraintLevel.
pub fn compute_constraint_level(state: &SurfaceTurbulenceState, coarse: &BasicParticleSystem, pos: Vec3) -> Real {
    let p = &state.params;
    let mut lvl = 0.0f32;
    for idn in neighbor_ids(&state.accel_coarse, p.res, pos, 1.5 * p.outer_radius) {
        if idn >= 0 && (idn as i64) < coarse.size() && coarse.is_active(idn as i64) {
            lvl += (-p.constraint_a * norm_square(coarse.get_pos(idn as i64) - pos)).exp();
        }
    }
    if lvl > 1.0 { lvl = 1.0; }
    ((-lvl.ln() / p.constraint_a).sqrt() - p.inner_radius) / (p.outer_radius - p.inner_radius)
}

/// Upstream computeConstraintGradient.
pub fn compute_constraint_gradient(state: &SurfaceTurbulenceState, coarse: &BasicParticleSystem, pos: Vec3) -> Vec3 {
    let p = &state.params;
    let mut gradient = Vec3::ZERO;
    for idn in neighbor_ids(&state.accel_coarse, p.res, pos, 1.5 * p.outer_radius) {
        if idn >= 0 && (idn as i64) < coarse.size() && coarse.is_active(idn as i64) {
            let q = coarse.get_pos(idn as i64);
            gradient += (pos - q) * (2.0 * p.constraint_a * (-p.constraint_a * norm_square(q - pos)).exp());
        }
    }
    normalized(gradient)
}

fn tangent_frame(n: Vec3) -> (Vec3, Vec3) {
    let vx = Vec3::new(1.0, 0.0, 0.0);
    let vy = Vec3::new(0.0, 1.0, 0.0);
    let dot_x = dot(n, vx);
    let dot_y = dot(n, vy);
    let t1 = normalized(if dot_x.abs() < dot_y.abs() { cross(n, vx) } else { cross(n, vy) });
    let t2 = normalized(cross(n, t1));
    (t1, t2)
}

fn linear_fit(sums: &mut [Real; 9], x: Real, y: Real, z: Real, w: Real) {
    sums[0] += w * x * x;
    sums[1] += w * y * y;
    sums[2] += w * x * y;
    sums[3] += w * x * z;
    sums[4] += w * y * z;
    sums[5] += w * x;
    sums[6] += w * y;
    sums[7] += w * z;
    sums[8] += w;
}
fn fit_det(s: &[Real; 9]) -> Real {
    let (swx2, swy2, swxy, swx, swy, sw) = (s[0], s[1], s[2], s[5], s[6], s[8]);
    -sw * swxy * swxy + 2.0 * swx * swxy * swy - swx2 * swy * swy - swx * swx * swy2 + sw * swx2 * swy2
}
fn fit_abc(s: &[Real; 9], det: Real) -> Vec3 {
    let (swx2, swy2, swxy, swxz, swyz, swx, swy, swz, sw) = (s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8]);
    (1.0 / det) * Vec3::new(
        swxz * (-swy * swy + sw * swy2) + swyz * (-sw * swxy + swx * swy) + swz * (swxy * swy - swx * swy2),
        swxz * (-sw * swxy + swx * swy) + swyz * (-swx * swx + sw * swx2) + swz * (swx * swxy - swx2 * swy),
        swxz * (swxy * swy - swx * swy2) + swyz * (swx * swxy - swx2 * swy) + swz * (-swxy * swxy + swx2 * swy2),
    )
}

/// Upstream computeSurfaceNormals kernel (pts).
pub fn compute_surface_normals(state: &SurfaceTurbulenceState, surf: &BasicParticleSystem, coarse: &BasicParticleSystem, normals: &mut ParticleDataImpl<Vec3>) {
    let p = &state.params;
    for idx in 0..surf.size() as usize {
        ensure_len(normals, idx);
        let pos = surf.get_pos(idx as i64);
        let gradient = compute_constraint_gradient(state, coarse, pos);
        let n = normalized(gradient);
        let (t1, t2) = tangent_frame(n);
        let mut s = [0.0f32; 9];
        for idn in neighbor_ids(&state.accel_surface, p.res, pos, p.normal_radius) {
            if idn < 0 || idn as i64 >= surf.size() || !surf.is_active(idn as i64) { continue; }
            for gpos in ghost_positions(p, surf.get_pos(idn as i64), p.normal_radius) {
                let x = dot(gpos - pos, t1);
                let y = dot(gpos - pos, t2);
                let z = dot(gpos - pos, n);
                let w = weight_surface_normal(p, norm(pos - gpos));
                linear_fit(&mut s, x, y, z, w);
            }
        }
        let det = fit_det(&s);
        if det == 0.0 {
            normals.data[idx] = Vec3::ZERO;
        } else {
            let abc = fit_abc(&s, det);
            let mut normal = -normalized(t1 * abc.x + t2 * abc.y - n);
            if dot(gradient, normal) < 0.0 { normal = -normal; }
            normals.data[idx] = normal;
        }
    }
}

/// Upstream computeAveragedNormals kernel (pts).
pub fn compute_averaged_normals(state: &mut SurfaceTurbulenceState, surf: &BasicParticleSystem, normals: &ParticleDataImpl<Vec3>) {
    let p = state.params;
    let n = surf.size() as usize;
    if state.temp_surface_vec3.len() < n { state.temp_surface_vec3.resize(n, Vec3::ZERO); }
    for idx in 0..n {
        let pos = surf.get_pos(idx as i64);
        let ids = neighbor_ids(&state.accel_surface, p.res, pos, p.normal_radius);
        let mut new_normal = Vec3::ZERO;
        for idn in ids {
            if idn < 0 || idn as usize >= normals.data.len() || idn as i64 >= surf.size() || !surf.is_active(idn as i64) { continue; }
            let w = weight_surface_normal(&p, norm(pos - surf.get_pos(idn as i64)));
            new_normal += normals.data[idn as usize] * w;
        }
        state.temp_surface_vec3[idx] = normalized(new_normal);
    }
}
/// Upstream assignNormals kernel (pts).
pub fn assign_normals(state: &SurfaceTurbulenceState, normals: &mut ParticleDataImpl<Vec3>, surf_size: i64) {
    for idx in 0..surf_size as usize {
        ensure_len(normals, idx);
        if idx < state.temp_surface_vec3.len() {
            normals.data[idx] = state.temp_surface_vec3[idx];
        }
    }
}

/// Upstream smoothSurfaceNormals.
pub fn smooth_surface_normals(state: &mut SurfaceTurbulenceState, surf: &BasicParticleSystem, normals: &mut ParticleDataImpl<Vec3>) {
    state.temp_surface_vec3.resize(surf.size() as usize, Vec3::ZERO);
    compute_averaged_normals(state, surf, normals);
    assign_normals(state, normals, surf.size());
}

/// Upstream addDeleteSurfacePoints.
pub fn add_delete_surface_points(state: &SurfaceTurbulenceState, surf: &mut BasicParticleSystem, coarse: &BasicParticleSystem) {
    let p = &state.params;
    let fixed_size = surf.size();
    for idx in 0..fixed_size {
        let pos = surf.get_pos(idx);
        let gradient = compute_constraint_gradient(state, coarse, pos);
        let mut tangent_displacement = Vec3::ZERO;
        for idn in neighbor_ids(&state.accel_surface, p.res, pos, p.tangent_radius) {
            if idn as i64 == idx || idn < 0 || idn as i64 >= surf.size() || !surf.is_active(idn as i64) { continue; }
            let dir_raw = pos - surf.get_pos(idn as i64);
            let length = norm(dir_raw);
            let dir = normalized(dir_raw);
            let dn = gradient * dot(dir, gradient);
            let dt = dir - dn;
            let w = weight_surface_tangent(p, length);
            tangent_displacement += dt * w;
        }
        if norm(tangent_displacement) != 0.0 {
            tangent_displacement = normalized(tangent_displacement);
        }
        let creation_pos = pos + tangent_displacement * p.mean_fine_distance;
        if is_in_domain(p, creation_pos) && !state.has_neighbor(&state.accel_surface, surf, creation_pos, p.mean_fine_distance - 1e-6) {
            surf.add_buffered(creation_pos, 0);
        }
    }
    surf.do_compress();
    surf.insert_buffered_particles();
    let fixed_size = surf.size();
    for idx in 0..fixed_size {
        if !is_in_domain(p, surf.get_pos(idx)) || state.has_neighbor_other_than_itself(&state.accel_surface, surf, idx as i32, 0.67 * p.mean_fine_distance) {
            let _ = surf.kill(idx);
        }
    }
    let fixed_size = surf.size();
    for idx in 0..fixed_size {
        let pos = surf.get_pos(idx);
        if !state.has_neighbor(&state.accel_coarse, coarse, pos, 2.0 * p.outer_radius) {
            let _ = surf.kill(idx);
        }
    }
    let fixed_size = surf.size();
    for idx in 0..fixed_size {
        let level = compute_constraint_level(state, coarse, surf.get_pos(idx));
        if level < -0.2 || level > 1.2 {
            let _ = surf.kill(idx);
        }
    }
    surf.do_compress();
    surf.insert_buffered_particles();
}

/// Upstream computeSurfaceDensities kernel (pts).
pub fn compute_surface_densities(state: &mut SurfaceTurbulenceState, surf: &BasicParticleSystem) {
    let p = state.params;
    let n = surf.size() as usize;
    if state.temp_surface_float.len() < n { state.temp_surface_float.resize(n, 0.0); }
    for idx in 0..n {
        let pos = surf.get_pos(idx as i64);
        let ids = neighbor_ids(&state.accel_surface, p.res, pos, p.normal_radius);
        let mut density = 0.0f32;
        for idn in ids {
            if idn < 0 || idn as i64 >= surf.size() || !surf.is_active(idn as i64) { continue; }
            for gpos in ghost_positions(&p, surf.get_pos(idn as i64), p.normal_radius) {
                density += weight_surface_normal(&p, norm(pos - gpos));
            }
        }
        state.temp_surface_float[idx] = density;
    }
}

/// Upstream computeSurfaceDisplacements kernel (pts).
pub fn compute_surface_displacements(state: &mut SurfaceTurbulenceState, surf: &BasicParticleSystem, normals: &ParticleDataImpl<Vec3>) {
    let p = state.params;
    let n = surf.size() as usize;
    if state.temp_surface_vec3.len() < n { state.temp_surface_vec3.resize(n, Vec3::ZERO); }
    if state.temp_surface_float.len() < n { state.temp_surface_float.resize(n, 0.0); }
    for idx in 0..n {
        let pos = surf.get_pos(idx as i64);
        let normal = normals.data[idx];
        let ids = neighbor_ids(&state.accel_surface, p.res, pos, p.normal_radius);
        let mut displacement_normal = Vec3::ZERO;
        let mut displacement_tangent = Vec3::ZERO;
        let mut w_total = 0.0f32;
        for idn in ids {
            if idn < 0 || idn as usize >= normals.data.len() || idn as i64 >= surf.size() || !surf.is_active(idn as i64) { continue; }
            for (gpos, g_normal) in ghost_positions_normals(&p, surf.get_pos(idn as i64), normals.data[idn as usize], p.normal_radius) {
                let dir = pos - gpos;
                let length = norm(dir);
                let mut dn = normal * dot(dir, normal);
                let dtv = dir - dn;
                if state.temp_surface_float[idn as usize] == 0.0 { continue; }
                let w = weight_surface_normal(&p, length) / state.temp_surface_float[idn as usize];
                let cross_vec = normalized(cross(normal, -dir));
                let projected_normal = normalized(g_normal - cross_vec * dot(cross_vec, g_normal));
                if dot(projected_normal, normal) < 0.0 || dot(normal + projected_normal, normal).abs() < 1e-6 { continue; }
                dn = normal * (-dot(normal + projected_normal, dir) / dot(normal, normal + projected_normal));
                displacement_normal += dn * w;
                displacement_tangent += normalized(dtv) * w;
                w_total += w;
            }
        }
        if w_total != 0.0 {
            displacement_normal /= w_total;
            displacement_tangent /= w_total;
        }
        displacement_normal *= 0.75;
        displacement_tangent *= 0.25 * p.mean_fine_distance;
        state.temp_surface_vec3[idx] = displacement_normal + displacement_tangent;
    }
}

/// Upstream applySurfaceDisplacements kernel (pts).
pub fn apply_surface_displacements(state: &SurfaceTurbulenceState, surf: &mut BasicParticleSystem) {
    for idx in 0..surf.size() {
        if (idx as usize) < state.temp_surface_vec3.len() {
            let np = surf.get_pos(idx) + state.temp_surface_vec3[idx as usize];
            surf.set_pos(idx, np);
        }
    }
}

/// Upstream regularizeSurfacePoints.
pub fn regularize_surface_points(state: &mut SurfaceTurbulenceState, surf: &mut BasicParticleSystem, normals: &ParticleDataImpl<Vec3>) {
    state.temp_surface_vec3.resize(surf.size() as usize, Vec3::ZERO);
    state.temp_surface_float.resize(surf.size() as usize, 0.0);
    compute_surface_densities(state, surf);
    compute_surface_displacements(state, surf, normals);
    apply_surface_displacements(state, surf);
}

/// Upstream constrainSurface kernel (pts).
pub fn constrain_surface(state: &SurfaceTurbulenceState, surf: &mut BasicParticleSystem, coarse: &BasicParticleSystem) {
    let p = &state.params;
    for idx in 0..surf.size() {
        let pos = surf.get_pos(idx);
        let level = compute_constraint_level(state, coarse, pos);
        if level > 1.0 {
            let g = compute_constraint_gradient(state, coarse, pos);
            surf.set_pos(idx, pos - g * ((p.outer_radius - p.inner_radius) * (level - 1.0)));
        } else if level < 0.0 {
            let g = compute_constraint_gradient(state, coarse, pos);
            surf.set_pos(idx, pos - g * ((p.outer_radius - p.inner_radius) * level));
        }
    }
}

/// Upstream interpolateNewWaveData kernel (pts).
pub fn interpolate_new_wave_data(state: &SurfaceTurbulenceState, surf: &BasicParticleSystem, wave_h: &mut ParticleDataImpl<Real>, wave_dt_h: &mut ParticleDataImpl<Real>, wave_seed: &mut ParticleDataImpl<Real>, wave_seed_amp: &mut ParticleDataImpl<Real>) {
    let p = &state.params;
    for idx in 0..surf.size() as usize {
        ensure_len(wave_h, idx);
        ensure_len(wave_dt_h, idx);
        ensure_len(wave_seed, idx);
        ensure_len(wave_seed_amp, idx);
        if surf.get_status(idx as i64) & PNEW != 0 {
            let pos = surf.get_pos(idx as i64);
            wave_h.data[idx] = 0.0;
            wave_dt_h.data[idx] = 0.0;
            let mut w_total = 0.0f32;
            for idn in neighbor_ids(&state.accel_surface, p.res, pos, p.tangent_radius) {
                if idn < 0 || idn as i64 >= surf.size() || !surf.is_active(idn as i64) { continue; }
                if surf.get_status(idn as i64) & PNEW != 0 { continue; }
                let w = weight_surface_tangent(p, norm(pos - surf.get_pos(idn as i64)));
                let iu = idn as usize;
                ensure_len(wave_h, iu);
                ensure_len(wave_dt_h, iu);
                ensure_len(wave_seed, iu);
                ensure_len(wave_seed_amp, iu);
                wave_h.data[idx] += w * wave_h.data[iu];
                wave_dt_h.data[idx] += w * wave_dt_h.data[iu];
                wave_seed.data[idx] += w * wave_seed.data[iu];
                wave_seed_amp.data[idx] += w * wave_seed_amp.data[iu];
                w_total += w;
            }
            if w_total != 0.0 {
                wave_h.data[idx] /= w_total;
                wave_dt_h.data[idx] /= w_total;
                wave_seed.data[idx] /= w_total;
                wave_seed_amp.data[idx] /= w_total;
            }
        }
    }
}

/// Upstream surfaceMaintenance.
#[allow(clippy::too_many_arguments)]
pub fn surface_maintenance(state: &mut SurfaceTurbulenceState, coarse: &BasicParticleSystem, surf: &mut BasicParticleSystem, normals: &mut ParticleDataImpl<Vec3>, wave_h: &mut ParticleDataImpl<Real>, wave_dt_h: &mut ParticleDataImpl<Real>, wave_seed: &mut ParticleDataImpl<Real>, wave_seed_amp: &mut ParticleDataImpl<Real>, nb_iterations: i32) {
    let mut count_iterations = nb_iterations;
    while count_iterations > 0 {
        add_delete_surface_points(state, surf, coarse);
        state.update_accel_surface(surf);
        compute_surface_normals(state, surf, coarse, normals);
        smooth_surface_normals(state, surf, normals);
        regularize_surface_points(state, surf, normals);
        state.update_accel_surface(surf);
        constrain_surface(state, surf, coarse);
        state.update_accel_surface(surf);
        interpolate_new_wave_data(state, surf, wave_h, wave_dt_h, wave_seed, wave_seed_amp);
        count_iterations -= 1;
    }
}

/// Upstream addSeed kernel (pts).
pub fn add_seed(surf: &BasicParticleSystem, wave_h: &mut ParticleDataImpl<Real>, wave_seed: &ParticleDataImpl<Real>) {
    for idx in 0..surf.size() as usize {
        ensure_len(wave_h, idx);
        if idx < wave_seed.data.len() {
            wave_h.data[idx] += wave_seed.data[idx];
        }
    }
}

/// Upstream computeSurfaceWaveNormal kernel (pts).
pub fn compute_surface_wave_normal(state: &mut SurfaceTurbulenceState, surf: &BasicParticleSystem, normals: &ParticleDataImpl<Vec3>, wave_h: &ParticleDataImpl<Real>) {
    let p = state.params;
    let n = surf.size() as usize;
    if state.temp_surface_vec3.len() < n { state.temp_surface_vec3.resize(n, Vec3::ZERO); }
    let vx = Vec3::new(1.0, 0.0, 0.0);
    let vy = Vec3::new(0.0, 1.0, 0.0);
    for idx in 0..n {
        let pos = surf.get_pos(idx as i64);
        let nvec = normalized(normals.data[idx]);
        let (t1, t2) = tangent_frame(nvec);
        let ids = neighbor_ids(&state.accel_surface, p.res, pos, p.tangent_radius);
        let mut s = [0.0f32; 9];
        for idn in ids {
            if idn < 0 || idn as usize >= wave_h.data.len() || idn as i64 >= surf.size() || !surf.is_active(idn as i64) { continue; }
            for gpos in ghost_positions(&p, surf.get_pos(idn as i64), p.tangent_radius) {
                let x = dot(gpos - pos, t1);
                let y = dot(gpos - pos, t2);
                let z = wave_h.data[idn as usize];
                let w = weight_surface_tangent(&p, norm(pos - gpos));
                linear_fit(&mut s, x, y, z, w);
            }
        }
        let det = fit_det(&s);
        if det == 0.0 {
            state.temp_surface_vec3[idx] = Vec3::ZERO;
        } else {
            let abc = fit_abc(&s, det);
            // upstream uses vx/vy (not t1/t2) here — kept faithful
            state.temp_surface_vec3[idx] = -normalized(vx * abc.x + vy * abc.y - Vec3::new(0.0, 0.0, 1.0));
        }
    }
}

/// Upstream computeSurfaceWaveLaplacians kernel (pts).
pub fn compute_surface_wave_laplacians(state: &mut SurfaceTurbulenceState, surf: &BasicParticleSystem, normals: &ParticleDataImpl<Vec3>, wave_h: &ParticleDataImpl<Real>) {
    let p = state.params;
    let n = surf.size() as usize;
    if state.temp_surface_float.len() < n { state.temp_surface_float.resize(n, 0.0); }
    if state.temp_surface_vec3.len() < n { state.temp_surface_vec3.resize(n, Vec3::ZERO); }
    for idx in 0..n {
        let p_pos = surf.get_pos(idx as i64);
        let p_normal = normals.data[idx];
        let (t1, t2) = tangent_frame(p_normal);
        let p_wave_normal = state.temp_surface_vec3[idx];
        let ph = wave_h.data[idx];
        if p_wave_normal.z == 0.0 {
            state.temp_surface_float[idx] = 0.0;
        } else {
            let ids = neighbor_ids(&state.accel_surface, p.res, p_pos, p.tangent_radius);
            let mut laplacian = 0.0f32;
            let mut w_total = 0.0f32;
            for idn in ids {
                if idn < 0 || idn as usize >= wave_h.data.len() || idn as i64 >= surf.size() || !surf.is_active(idn as i64) { continue; }
                let nh = wave_h.data[idn as usize];
                for gpos in ghost_positions(&p, surf.get_pos(idn as i64), p.tangent_radius) {
                    let dir = gpos - p_pos;
                    let length_dir = norm(dir);
                    if length_dir < 1e-5 { continue; }
                    let tangent_dir = normalized(dir - p_normal * dot(dir, p_normal)) * length_dir;
                    let dir_x = dot(tangent_dir, t1);
                    let dir_y = dot(tangent_dir, t2);
                    let dz = nh - ph - (-p_wave_normal.x / p_wave_normal.z) * dir_x - (-p_wave_normal.y / p_wave_normal.z) * dir_y;
                    let w = weight_surface_tangent(&p, norm(p_pos - gpos));
                    w_total += w;
                    laplacian += scalar_clamp(w * 4.0 * dz / (length_dir * length_dir), -100.0, 100.0);
                }
            }
            state.temp_surface_float[idx] = if w_total != 0.0 { laplacian / w_total } else { 0.0 };
        }
    }
}

/// Upstream evolveWave kernel (pts).
pub fn evolve_wave(state: &SurfaceTurbulenceState, surf: &BasicParticleSystem, wave_h: &mut ParticleDataImpl<Real>, wave_dt_h: &mut ParticleDataImpl<Real>, wave_seed: &ParticleDataImpl<Real>) {
    let p = &state.params;
    for idx in 0..surf.size() as usize {
        ensure_len(wave_h, idx);
        ensure_len(wave_dt_h, idx);
        let seed = if idx < wave_seed.data.len() { wave_seed.data[idx] } else { 0.0 };
        wave_dt_h.data[idx] += p.wave_speed * p.wave_speed * p.dt * state.temp_surface_float.get(idx).copied().unwrap_or(0.0);
        wave_dt_h.data[idx] /= 1.0 + p.dt * p.wave_damping;
        wave_h.data[idx] += p.dt * wave_dt_h.data[idx];
        wave_h.data[idx] /= 1.0 + p.dt * p.wave_damping;
        wave_h.data[idx] -= seed;
        let lim = p.wave_max_frequency * p.wave_max_amplitude;
        wave_dt_h.data[idx] = scalar_clamp(wave_dt_h.data[idx], -lim, lim);
        wave_h.data[idx] = scalar_clamp(wave_h.data[idx], -p.wave_max_amplitude, p.wave_max_amplitude);
    }
}

/// Upstream computeSurfaceCurvature kernel (pts).
pub fn compute_surface_curvature(state: &mut SurfaceTurbulenceState, surf: &BasicParticleSystem, normals: &ParticleDataImpl<Vec3>) {
    let p = state.params;
    let n = surf.size() as usize;
    if state.temp_surface_float.len() < n { state.temp_surface_float.resize(n, 0.0); }
    for idx in 0..n {
        let p_pos = surf.get_pos(idx as i64);
        let p_normal = normals.data[idx];
        let ids = neighbor_ids(&state.accel_surface, p.res, p_pos, p.normal_radius);
        let mut w_total = 0.0f32;
        let mut curv = 0.0f32;
        for idn in ids {
            if idn < 0 || idn as usize >= normals.data.len() || idn as i64 >= surf.size() || !surf.is_active(idn as i64) { continue; }
            for (gpos, g_normal) in ghost_positions_normals(&p, surf.get_pos(idn as i64), normals.data[idn as usize], p.normal_radius) {
                let dir = p_pos - gpos;
                if dot(p_normal, g_normal) < 0.0 { continue; }
                let dist = norm(dir);
                if dist < p.normal_radius / 100.0 { continue; }
                let distn = dot(dir, p_normal);
                let w = weight_surface_normal(&p, dist);
                curv += w * distn;
                w_total += w;
            }
        }
        if w_total != 0.0 { curv /= w_total; }
        state.temp_surface_float[idx] = curv.abs();
    }
}

/// Upstream smoothCurvature kernel (pts).
pub fn smooth_curvature(state: &SurfaceTurbulenceState, surf: &BasicParticleSystem, wave_source: &mut ParticleDataImpl<Real>) {
    let p = &state.params;
    for idx in 0..surf.size() as usize {
        ensure_len(wave_source, idx);
        let p_pos = surf.get_pos(idx as i64);
        let mut curv = 0.0f32;
        let mut w_total = 0.0f32;
        for idn in neighbor_ids(&state.accel_surface, p.res, p_pos, p.normal_radius) {
            if idn < 0 || idn as usize >= state.temp_surface_float.len() || idn as i64 >= surf.size() || !surf.is_active(idn as i64) { continue; }
            let w = weight_surface_normal(p, norm(p_pos - surf.get_pos(idn as i64)));
            curv += w * state.temp_surface_float[idn as usize];
            w_total += w;
        }
        if w_total != 0.0 { curv /= w_total; }
        wave_source.data[idx] = curv;
    }
}

/// Upstream seedWaves kernel (pts).
pub fn seed_waves(state: &SurfaceTurbulenceState, surf: &BasicParticleSystem, wave_seed: &mut ParticleDataImpl<Real>, wave_seed_amp: &mut ParticleDataImpl<Real>, wave_source: &mut ParticleDataImpl<Real>) {
    let p = &state.params;
    for idx in 0..surf.size() as usize {
        ensure_len(wave_seed, idx);
        ensure_len(wave_seed_amp, idx);
        ensure_len(wave_source, idx);
        let source = smoothstep(
            p.wave_seeding_curvature_threshold_region_center - p.wave_seeding_curvature_threshold_region_radius,
            p.wave_seeding_curvature_threshold_region_center + p.wave_seeding_curvature_threshold_region_radius,
            wave_source.data[idx],
        ) * 2.0 - 1.0;
        let freq = p.wave_seed_frequency;
        let theta = p.dt * state.frame_count as Real * p.wave_speed * freq;
        let costheta = theta.cos();
        let max_seed_amplitude = p.wave_max_seeding_amplitude * p.wave_max_amplitude;
        wave_seed_amp.data[idx] = scalar_clamp(wave_seed_amp.data[idx] + source * p.wave_seed_step_size_ratio_of_max * max_seed_amplitude, 0.0, max_seed_amplitude);
        wave_seed.data[idx] = wave_seed_amp.data[idx] * costheta;
        wave_source.data[idx] = if source >= 0.0 { 1.0 } else { 0.0 };
    }
}

/// Upstream surfaceWaves.
pub fn surface_waves(state: &mut SurfaceTurbulenceState, surf: &BasicParticleSystem, normals: &ParticleDataImpl<Vec3>, wave_h: &mut ParticleDataImpl<Real>, wave_dt_h: &mut ParticleDataImpl<Real>, wave_source: &mut ParticleDataImpl<Real>, wave_seed: &mut ParticleDataImpl<Real>, wave_seed_amp: &mut ParticleDataImpl<Real>) {
    if state.temp_surface_vec3.len() < surf.size() as usize { state.temp_surface_vec3.resize(surf.size() as usize, Vec3::ZERO); }
    if state.temp_surface_float.len() < surf.size() as usize { state.temp_surface_float.resize(surf.size() as usize, 0.0); }
    add_seed(surf, wave_h, wave_seed);
    compute_surface_wave_normal(state, surf, normals, wave_h);
    compute_surface_wave_laplacians(state, surf, normals, wave_h);
    evolve_wave(state, surf, wave_h, wave_dt_h, wave_seed);
    compute_surface_curvature(state, surf, normals);
    smooth_curvature(state, surf, wave_source);
    seed_waves(state, surf, wave_seed, wave_seed_amp, wave_source);
}

/// Set upstream params and derived values (particleSurfaceTurbulence prologue).
#[allow(clippy::too_many_arguments)]
pub fn set_params(state: &mut SurfaceTurbulenceState, res: i32, outer_radius: Real, surface_density: i32, nb_iterations: i32, dt: Real, wave_speed: Real, wave_damping: Real, wave_seed_frequency: Real, wave_max_amplitude: Real, wave_max_frequency: Real, wave_max_seeding_amplitude: Real, thresh_center: Real, thresh_radius: Real, step_ratio: Real) {
    let p = &mut state.params;
    p.res = res;
    p.outer_radius = outer_radius;
    p.surface_density = surface_density;
    p.nb_surface_maintenance_iterations = nb_iterations;
    p.dt = dt;
    p.wave_speed = wave_speed;
    p.wave_damping = wave_damping;
    p.wave_seed_frequency = wave_seed_frequency;
    p.wave_max_amplitude = wave_max_amplitude;
    p.wave_max_frequency = wave_max_frequency;
    p.wave_max_seeding_amplitude = wave_max_seeding_amplitude;
    p.wave_seeding_curvature_threshold_region_center = thresh_center;
    p.wave_seeding_curvature_threshold_region_radius = thresh_radius;
    p.wave_seed_step_size_ratio_of_max = step_ratio;
    p.inner_radius = outer_radius / 2.0;
    p.mean_fine_distance = core::f32::consts::PI * (outer_radius + p.inner_radius) / surface_density as Real;
    // weightKernelCoarseDensity(outer+inner) == 0 (distance > radius)
    let w = exponential_weight(outer_radius + p.inner_radius, outer_radius, 2.0);
    p.constraint_a = (2.0 / (1.0 + w)).ln() / (((outer_radius + p.inner_radius) / 2.0).powi(2) - p.inner_radius * p.inner_radius);
    p.normal_radius = 0.5 * (outer_radius + p.inner_radius);
    p.tangent_radius = 2.1 * p.mean_fine_distance;
    p.bnd_xm = 2.0;
    p.bnd_ym = 2.0;
    p.bnd_zm = 2.0;
    p.bnd_xp = (res - 2) as Real;
    p.bnd_yp = (res - 2) as Real;
    p.bnd_zp = (res - 2) as Real;
}

/// Upstream particleSurfaceTurbulence (chrono prints dropped).
#[allow(clippy::too_many_arguments)]
pub fn particle_surface_turbulence(state: &mut SurfaceTurbulenceState, flags: &FlagGrid, coarse_parts: &mut BasicParticleSystem, coarse_prev_pos: &mut ParticleDataImpl<Vec3>, surf_points: &mut BasicParticleSystem, surface_normals: &mut ParticleDataImpl<Vec3>, wave_h: &mut ParticleDataImpl<Real>, wave_dt_h: &mut ParticleDataImpl<Real>, displaced: &mut BasicParticleSystem, wave_source: &mut ParticleDataImpl<Real>, wave_seed: &mut ParticleDataImpl<Real>, wave_seed_amp: &mut ParticleDataImpl<Real>, res: i32, outer_radius: Real, surface_density: i32, nb_iterations: i32, dt: Real, wave_speed: Real, wave_damping: Real, wave_seed_frequency: Real, wave_max_amplitude: Real, wave_max_frequency: Real, wave_max_seeding_amplitude: Real, thresh_center: Real, thresh_radius: Real, step_ratio: Real) {
    set_params(state, res, outer_radius, surface_density, nb_iterations, dt, wave_speed, wave_damping, wave_seed_frequency, wave_max_amplitude, wave_max_frequency, wave_max_seeding_amplitude, thresh_center, thresh_radius, step_ratio);
    if state.frame_count == 0 {
        let mean_fine = state.params.mean_fine_distance;
        let coarse_res = (2.0 * res as Real / outer_radius) as i32;
        let surface_res = (1.0 * res as Real / (2.0 * mean_fine)) as i32;
        state.accel_coarse.init(coarse_res);
        state.accel_surface.init(surface_res);
        state.update_accel_coarse(coarse_parts);
        init_fines(state, coarse_parts, surf_points, flags);
        let iters = 6 * nb_iterations;
        surface_maintenance(state, coarse_parts, surf_points, surface_normals, wave_h, wave_dt_h, wave_seed, wave_seed_amp, iters);
        for idx in 0..surf_points.size() as usize {
            ensure_len(wave_h, idx);
            ensure_len(wave_dt_h, idx);
            ensure_len(wave_seed, idx);
            ensure_len(wave_seed_amp, idx);
            wave_h.data[idx] = 0.0;
            wave_dt_h.data[idx] = 0.0;
            wave_seed.data[idx] = 0.0;
            wave_seed_amp.data[idx] = 0.0;
        }
    } else {
        state.update_accel_coarse_prev(coarse_prev_pos);
        advect_surface_points(state, surf_points, coarse_parts, coarse_prev_pos);
        state.update_accel_surface(surf_points);
        state.update_accel_coarse(coarse_parts);
        surface_maintenance(state, coarse_parts, surf_points, surface_normals, wave_h, wave_dt_h, wave_seed, wave_seed_amp, nb_iterations);
        surface_waves(state, surf_points, surface_normals, wave_h, wave_dt_h, wave_source, wave_seed, wave_seed_amp);
    }
    // external pdata is not auto-compacted with the particle system
    // (upstream registers it); truncate stale trailing entries.
    let surf_len = surf_points.size() as usize;
    surface_normals.data.resize(surf_len, Vec3::ZERO);
    wave_h.data.resize(surf_len, 0.0);
    wave_dt_h.data.resize(surf_len, 0.0);
    wave_source.data.resize(surf_len, 0.0);
    wave_seed.data.resize(surf_len, 0.0);
    wave_seed_amp.data.resize(surf_len, 0.0);
    state.frame_count += 1;
    for id in 0..coarse_parts.size() {
        let status = coarse_parts.get_status(id);
        if (status & PNEW) == 0 && (status & PDELETE) == 0 {
            ensure_len(coarse_prev_pos, id as usize);
            coarse_prev_pos.data[id as usize] = coarse_parts.get_pos(id);
        }
    }
    displaced.clear();
    for idx in 0..surf_points.size() {
        if (surf_points.get_status(idx) & PDELETE) == 0 {
            ensure_len(surface_normals, idx as usize);
            ensure_len(wave_h, idx as usize);
            let np = surf_points.get_pos(idx) + surface_normals.data[idx as usize] * wave_h.data[idx as usize];
            displaced.add_particle(np);
        }
    }
}

/// Upstream debugCheckParts (Err instead of exit(1)).
pub fn debug_check_parts(parts: &BasicParticleSystem, flags: &FlagGrid) -> Result<(), Error> {
    for idx in 0..parts.size() {
        let pos = parts.get_pos(idx);
        let p = Vec3i::new(pos.x as i32, pos.y as i32, pos.z as i32);
        if !flags.is_in_bounds(p) {
            return Err(Error::new(format!("bad position??? {} {:?}", idx, pos)));
        }
    }
    Ok(())
}

#[allow(unused_imports)]

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    use crate::particle::{PdataReal, PdataVec3};
    use crate::vectorbase::Vec3i;

    fn test_state() -> SurfaceTurbulenceState {
        let mut s = SurfaceTurbulenceState::new();
        set_params(&mut s, 9, 1.0, 20, 4, 0.005, 16.0, 0.0, 4.0, 0.25, 800.0, 0.5, 0.025, 0.01, 0.05);
        s
    }

    fn border_flags(size: Vec3i) -> FlagGrid {
        let mut f = FlagGrid::flag_new(size, true);
        f.set_const(TYPE_FLUID);
        for k in 0..size.z { for j in 0..size.y { for i in 0..size.x {
            if i == 0 || j == 0 || k == 0 || i == size.x - 1 || j == size.y - 1 || k == size.z - 1 {
                f.set(i, j, k, TYPE_OBSTACLE);
            }
        } } }
        f
    }

    #[test] fn weights_params_exact() {
        assert_eq!(triangular_weight(0.5, 1.0), 0.5);
        assert_eq!(exponential_weight(2.0, 1.0, 2.0), 0.0);
        assert_eq!(exponential_weight(0.0, 1.0, 2.0), 1.0);
        assert!((exponential_weight(1.0, 1.0, 2.0) - (-2.0f32).exp()).abs() < 1e-7);
        assert_eq!(smoothstep(0.0, 1.0, 0.5), 0.5);
        assert_eq!(smoothstep(0.0, 1.0, 0.0), 0.0);
        assert_eq!(smoothstep(0.0, 1.0, 1.0), 1.0);
        assert_eq!(smoothstep(2.0, 4.0, 3.0), 0.5);
        let s = test_state();
        let p = &s.params;
        assert_eq!(p.inner_radius, 0.5);
        let expect_mean = core::f32::consts::PI * 1.5 / 20.0;
        assert!((p.mean_fine_distance - expect_mean).abs() < 1e-7);
        assert!((p.constraint_a - (2.0f32).ln() / 0.3125).abs() < 1e-5, "{}", p.constraint_a);
        assert_eq!(p.normal_radius, 0.75);
        assert!((p.tangent_radius - 2.1 * expect_mean).abs() < 1e-7);
        assert_eq!(p.bnd_xp, 7.0);
        // accel grid cell assignment
        let mut accel = ParticleAccelGrid::new();
        accel.init(5);
        let mut parts = BasicParticleSystem::basic_new();
        parts.add_particle(Vec3::new(1.0, 1.0, 1.0));
        parts.add_particle(Vec3::new(9.9, 0.0, 0.0));
        parts.add_particle(Vec3::new(-3.0, 5.0, 5.0));
        accel.fill_with_basic(&parts, 10);
        assert_eq!(accel.indices[accel.flat(0, 0, 0)], vec![0]);
        assert_eq!(accel.indices[accel.flat(0, 2, 2)], vec![2]);
        assert_eq!(accel.indices[accel.flat(4, 0, 0)], vec![1]);
    }

    #[test] fn constraint_exact() {
        let mut s = test_state();
        s.accel_coarse.init(18);
        let mut coarse = BasicParticleSystem::basic_new();
        coarse.add_particle(Vec3::new(4.5, 4.5, 4.5));
        s.update_accel_coarse(&coarse);
        let pos = Vec3::new(4.5, 4.5, 4.5);
        assert_eq!(compute_constraint_level(&s, &coarse, pos), -1.0);
        let a = s.params.constraint_a;
        let d = ((2.0f32).ln() / a).sqrt();
        let lvl = compute_constraint_level(&s, &coarse, pos + Vec3::new(d, 0.0, 0.0));
        let expect = (d - 0.5) / 0.5;
        assert!((lvl - expect).abs() < 1e-4, "{} vs {}", lvl, expect);
        let g = compute_constraint_gradient(&s, &coarse, pos + Vec3::new(0.3, 0.0, 0.0));
        assert!(norm(g - Vec3::new(1.0, 0.0, 0.0)) < 1e-6, "{:?}", g);
    }

    #[test] fn init_fines_and_advect_exact() {
        let size = Vec3i::new(9, 9, 9);
        let flags = border_flags(size);
        let mut s = test_state();
        s.accel_coarse.init(18);
        let mut coarse = BasicParticleSystem::basic_new();
        coarse.add_particle(Vec3::new(1.5, 4.5, 4.5));
        s.update_accel_coarse(&coarse);
        let mut surf = BasicParticleSystem::basic_new();
        init_fines(&s, &coarse, &mut surf, &flags);
        // independent expected count following upstream loop formulas
        let p = s.params;
        let discretization = (core::f32::consts::PI * (p.outer_radius + p.inner_radius) / p.mean_fine_distance) as u32;
        let dtheta = 2.0 * p.mean_fine_distance / (p.outer_radius + p.inner_radius);
        let mut expect_count = 0usize;
        for i in 0..=discretization / 2 {
            let disc2 = (2.0 * core::f32::consts::PI * (i as Real * dtheta).sin() / dtheta).floor() + 1.0;
            let mut phi = 0.0f32;
            while phi < 2.0 * core::f32::consts::PI {
                expect_count += 1;
                phi += 2.0 * core::f32::consts::PI / disc2;
            }
        }
        assert_eq!(surf.size() as usize, expect_count);
        for idx in 0..surf.size() {
            assert!((norm(surf.get_pos(idx) - Vec3::new(1.5, 4.5, 4.5)) - 1.0).abs() < 1e-5);
        }
        // advect: prev (4.5,4.5,4.5) -> curr (5.5,4.5,4.5), surf point on top of prev
        let mut coarse2 = BasicParticleSystem::basic_new();
        coarse2.add_particle(Vec3::new(5.5, 4.5, 4.5));
        let prev = PdataVec3::from_data(vec![Vec3::new(4.5, 4.5, 4.5)]);
        s.update_accel_coarse_prev(&prev);
        let mut surf2 = BasicParticleSystem::basic_new();
        surf2.add_particle(Vec3::new(4.5, 4.5, 4.5));
        surf2.add_particle(Vec3::new(1.5, 1.5, 1.5));
        advect_surface_points(&s, &mut surf2, &coarse2, &prev);
        assert_eq!(surf2.get_pos(0), Vec3::new(5.5, 4.5, 4.5));
        assert_eq!(surf2.get_pos(1), Vec3::new(1.5, 1.5, 1.5));
    }

    #[test] fn normals_det0_and_wave_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut s = test_state();
        s.accel_coarse.init(18);
        s.accel_surface.init(19);
        let mut coarse = BasicParticleSystem::basic_new();
        coarse.add_particle(Vec3::new(4.5, 4.5, 4.5));
        s.update_accel_coarse(&coarse);
        let mut surf = BasicParticleSystem::basic_new();
        surf.add_particle(Vec3::new(5.5, 4.5, 4.5));
        s.update_accel_surface(&surf);
        let mut normals = PdataVec3::from_data(vec![Vec3::ZERO]);
        compute_surface_normals(&s, &surf, &coarse, &mut normals);
        assert_eq!(normals.data[0], Vec3::ZERO);
        // evolve wave exact (params dt=0.01 waveSpeed=16 damping=0, no clamping by large max)
        s.params.dt = 0.01;
        s.params.wave_max_amplitude = 10.0;
        s.temp_surface_float = vec![2.0];
        let mut h = PdataReal::from_data(vec![0.5]);
        let mut dth = PdataReal::from_data(vec![1.0]);
        let seed = PdataReal::from_data(vec![0.1]);
        evolve_wave(&s, &surf, &mut h, &mut dth, &seed);
        assert!((dth.data[0] - 6.12).abs() < 1e-5, "{}", dth.data[0]);
        assert!((h.data[0] - 0.4612).abs() < 1e-5, "{}", h.data[0]);
        // seed waves: theta=0 at frame 0
        let mut source = PdataReal::from_data(vec![0.025]);
        let mut seed2 = PdataReal::from_data(vec![0.0]);
        let mut amp = PdataReal::from_data(vec![0.0]);
        s.params.wave_max_amplitude = 0.25;
        seed_waves(&s, &surf, &mut seed2, &mut amp, &mut source);
        assert_eq!(amp.data[0], 0.0);
        assert_eq!(seed2.data[0], 0.0);
        assert_eq!(source.data[0], 1.0);
        let mut source1 = PdataReal::from_data(vec![1.0]);
        seed_waves(&s, &surf, &mut seed2, &mut amp, &mut source1);
        assert!((amp.data[0] - 0.00625).abs() < 1e-7, "{}", amp.data[0]);
        assert!((seed2.data[0] - 0.00625).abs() < 1e-7);
        assert_eq!(source1.data[0], 1.0);
        let _ = size;
    }

    #[test] fn main_flow_smoke() {
        let size = Vec3i::new(9, 9, 9);
        let flags = border_flags(size);
        let mut s = SurfaceTurbulenceState::new();
        let mut coarse = BasicParticleSystem::basic_new();
        coarse.add_particle(Vec3::new(1.5, 4.5, 4.5));
        coarse.add_particle(Vec3::new(4.5, 4.5, 4.5));
        let mut prev = PdataVec3::from_data(vec![Vec3::ZERO, Vec3::ZERO]);
        let mut surf = BasicParticleSystem::basic_new();
        let mut normals = PdataVec3::from_data(vec![]);
        let mut wave_h = PdataReal::from_data(vec![]);
        let mut wave_dt_h = PdataReal::from_data(vec![]);
        let mut displaced = BasicParticleSystem::basic_new();
        let mut wave_source = PdataReal::from_data(vec![]);
        let mut wave_seed = PdataReal::from_data(vec![]);
        let mut wave_seed_amp = PdataReal::from_data(vec![]);
        let call = |s: &mut SurfaceTurbulenceState, coarse: &mut BasicParticleSystem, prev: &mut ParticleDataImpl<Vec3>, surf: &mut BasicParticleSystem, normals: &mut ParticleDataImpl<Vec3>, wave_h: &mut ParticleDataImpl<Real>, wave_dt_h: &mut ParticleDataImpl<Real>, displaced: &mut BasicParticleSystem, wave_source: &mut ParticleDataImpl<Real>, wave_seed: &mut ParticleDataImpl<Real>, wave_seed_amp: &mut ParticleDataImpl<Real>| {
            particle_surface_turbulence(s, &flags, coarse, prev, surf, normals, wave_h, wave_dt_h, displaced, wave_source, wave_seed, wave_seed_amp, 9, 1.0, 20, 1, 0.005, 16.0, 0.0, 4.0, 0.25, 800.0, 0.5, 0.025, 0.01, 0.05);
        };
        call(&mut s, &mut coarse, &mut prev, &mut surf, &mut normals, &mut wave_h, &mut wave_dt_h, &mut displaced, &mut wave_source, &mut wave_seed, &mut wave_seed_amp);
        assert_eq!(s.frame_count, 1);
        assert!(surf.size() > 0);
        assert!(surf.data.iter().all(|p| p.pos.is_valid()));
        assert_eq!(wave_h.data.len(), surf.size() as usize);
        assert!(wave_h.data.iter().all(|v| *v == 0.0));
        assert!(displaced.size() > 0);
        call(&mut s, &mut coarse, &mut prev, &mut surf, &mut normals, &mut wave_h, &mut wave_dt_h, &mut displaced, &mut wave_source, &mut wave_seed, &mut wave_seed_amp);
        assert_eq!(s.frame_count, 2);
        assert!(surf.data.iter().all(|p| p.pos.is_valid()));
        assert!(wave_h.data.iter().all(|v| v.is_finite()));
        assert!(debug_check_parts(&coarse, &flags).is_ok());
        coarse.add_particle(Vec3::new(100.0, 4.5, 4.5));
        assert!(debug_check_parts(&coarse, &flags).is_err());
    }
}
