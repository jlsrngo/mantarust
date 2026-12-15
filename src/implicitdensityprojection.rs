//! Port of upstream source/plugin/implicitdensityprojection.cpp.
//! Deviations: std::random_shuffle in resampeOverfullCells replaced by
//! a thread_local RandomStream(1) Fisher-Yates (upstream shuffle is
//! libc-rand dependent); mapQuadratic arg of mapMACToPartPositions is
//! unused upstream and dropped.

use crate::grid::{cell_type::*, FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::particle::{BasicParticleSystem, ParticleDataImpl, ParticleIndexSystem};
use crate::randomstream::RandomStream;
use crate::vectorbase::{norm, Real, Vec3, Vec3i};
use std::cell::RefCell;

thread_local! {
    static IDP_RAND: RefCell<RandomStream> = RefCell::new(RandomStream::new(1));
}

fn trunc3(p: Vec3) -> Vec3i { Vec3i::new(p.x as i32, p.y as i32, p.z as i32) }

fn kn_clear_fluid_flags(flags: &mut FlagGrid) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if flags.is_fluid(i, j, k) {
            let v = (*flags.get(i, j, k) | TYPE_EMPTY) & !TYPE_FLUID;
            *flags.get_mut(i, j, k) = v;
        }
    }
}

/// Upstream markFluidAndBoundaryCells.
pub fn mark_fluid_and_boundary_cells(particles: &BasicParticleSystem, flags: &mut FlagGrid, delta_x: &mut VecGrid, phi_obs: &RealGrid, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    kn_clear_fluid_flags(flags);
    delta_x.clear();
    let is3 = flags.is_3d();
    for idx in 0..particles.size() {
        if !particles.is_active(idx) { continue; }
        if let Some(t) = ptype { if t.data[idx as usize] & exclude != 0 { continue; } }
        let pos = particles.get_pos(idx);
        let p = trunc3(pos);
        if flags.is_in_bounds(p) && flags.is_empty_pos(p) {
            let v = (*flags.get_pos(p) | TYPE_FLUID) & !TYPE_EMPTY;
            *flags.get_pos_mut(p) = v;
        } else if flags.is_in_bounds(p) && flags.is_obstacle_pos(p) {
            let mut dist = phi_obs.get_interpolated(pos);
            if dist > 0.0 { continue; }
            let eps = 1.0e-3f32;
            let mut dir = Vec3::ZERO;
            dir.x = (phi_obs.get_interpolated(pos + Vec3::new(eps, 0.0, 0.0)) - phi_obs.get_interpolated(pos + Vec3::new(-eps, 0.0, 0.0))) / (2.0 * eps);
            dir.y = (phi_obs.get_interpolated(pos + Vec3::new(0.0, eps, 0.0)) - phi_obs.get_interpolated(pos + Vec3::new(0.0, -eps, 0.0))) / (2.0 * eps);
            if is3 {
                dir.z = (phi_obs.get_interpolated(pos + Vec3::new(0.0, 0.0, eps)) - phi_obs.get_interpolated(pos + Vec3::new(0.0, 0.0, -eps))) / (2.0 * eps);
            }
            if dist < -1.0 { dist = -1.0; }
            dir = dir * (-(dist + 1.0e-2));
            let (i, j, k) = (p.x, p.y, p.z);
            if dir.x.abs() > delta_x.get(i, j, k).x.abs() { delta_x.get_mut(i, j, k).x = dir.x; }
            if dir.x.abs() > delta_x.get(i + 1, j, k).x.abs() { delta_x.get_mut(i + 1, j, k).x = dir.x; }
            if dir.y.abs() > delta_x.get(i, j, k).y.abs() { delta_x.get_mut(i, j, k).y = dir.y; }
            if dir.y.abs() > delta_x.get(i, j + 1, k).y.abs() { delta_x.get_mut(i, j + 1, k).y = dir.y; }
            if is3 {
                if dir.z.abs() > delta_x.get(i, j, k).z.abs() { delta_x.get_mut(i, j, k).z = dir.z; }
                if dir.z.abs() > delta_x.get(i, j, k + 1).z.abs() { delta_x.get_mut(i, j, k + 1).z = dir.z; }
            }
        }
    }
}

/// Upstream knComputeDensity kernel (Real instantiation, bnd=0).
/// Faithful bug: face/edge/vertex neighbor classification uses the cell
/// index k instead of the loop variable n (upstream precedence kept).
pub fn kn_compute_density(density: &mut RealGrid, flags_tmp: &FlagGrid, flags: &mut FlagGrid, delta_x: &VecGrid, dt: Real, mass: Real, no_density_clamping: bool) {
    let (sx, sy, sz, is3) = (density.get_size_x(), density.get_size_y(), density.get_size_z(), density.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let idxv = flags.base().index(i, j, k) as usize;
        if flags.is_fluid_idx(idxv as crate::general::IndexInt) {
            let mut dens = 1.0 - density.data()[idxv] * mass;
            dens -= delta_x.data()[idxv].x - delta_x.get(i + 1, j, k).x + delta_x.data()[idxv].y - delta_x.get(i, j + 1, k).y;
            if is3 {
                dens -= delta_x.data()[idxv].z - delta_x.get(i, j, k + 1).z;
            }
            let mut is_surface = flags_tmp.is_empty_cell(i - 1, j, k) || flags_tmp.is_empty_cell(i + 1, j, k) || flags_tmp.is_empty_cell(i, j - 1, k) || flags_tmp.is_empty_cell(i, j + 1, k);
            if is3 {
                is_surface = is_surface || flags_tmp.is_empty_cell(i, j, k - 1) || flags_tmp.is_empty_cell(i, j, k + 1);
            }
            if is3 {
                let nn = [0.25f32, 0.75, 0.25];
                for l in -1..2 {
                    for m in -1..2 {
                        for n in -1..2 {
                            if flags.is_obstacle(i + l, j + m, k + n) || flags.is_empty_cell(i + l, j + m, k + n) {
                                if (l == 0 && m == 0) || (l == 0 && k == 0) || (m == 0 && k == 0) {
                                    dens -= nn[(l + 1) as usize] * nn[(m + 1) as usize] * nn[(n + 1) as usize] * mass * 4.0;
                                } else if (l != 0 && m != 0) || (l != 0 && k != 0) || (m != 0 && k != 0) {
                                    dens -= nn[(l + 1) as usize] * nn[(m + 1) as usize] * nn[(n + 1) as usize] * mass * 2.0;
                                } else {
                                    dens -= nn[(l + 1) as usize] * nn[(m + 1) as usize] * nn[(n + 1) as usize] * mass;
                                }
                            }
                        }
                    }
                }
            }
            if is_surface && dens > 0.0 {
                flags.data_mut()[idxv] = TYPE_EMPTY;
                dens = 0.0;
            }
            if !no_density_clamping {
                if dens < -0.5 { dens = -0.5; }
                if dens > 0.5 { dens = 0.5; }
                dens /= dt;
            }
            density.data_mut()[idxv] = dens;
        } else {
            density.data_mut()[idxv] = 0.0;
        }
    }
}

/// Upstream mapMassRealHelper<Real>.
pub fn map_mass_real_helper(flags: &mut FlagGrid, density: &mut RealGrid, parts: &BasicParticleSystem, source: &ParticleDataImpl<Real>, delta_x: &mut VecGrid, phi_obs: &RealGrid, dt: Real, particle_mass: Real, no_density_clamping: bool) {
    mark_fluid_and_boundary_cells(parts, flags, delta_x, phi_obs, None, 0);
    let mut tmp = RealGrid::new(flags.get_size(), flags.is_3d());
    let flags_tmp = flags.clone();
    density.clear();
    for idx in 0..parts.size() as usize {
        if !parts.is_active(idx as i64) { continue; }
        tmp.set_interpolated(parts.data[idx].pos, source.data[idx], density);
    }
    kn_compute_density(density, &flags_tmp, flags, delta_x, dt, particle_mass, no_density_clamping);
}

/// Upstream mapMassToGrid.
pub fn map_mass_to_grid(flags: &mut FlagGrid, density: &mut RealGrid, parts: &BasicParticleSystem, source: &ParticleDataImpl<Real>, delta_x: &mut VecGrid, phi_obs: &RealGrid, dt: Real, particle_mass: Real, no_density_clamping: bool) {
    map_mass_real_helper(flags, density, parts, source, delta_x, phi_obs, dt, particle_mass, no_density_clamping);
}

/// Upstream knRemoveEmptyLambdas kernel (bnd=1).
pub fn kn_remove_empty_lambdas(flags: &FlagGrid, lambda: &mut RealGrid) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if flags.is_empty_cell(i, j, k) {
            lambda.set(i, j, k, 0.0);
        }
    }
}

/// Upstream knComputeDeltaX kernel.
pub fn kn_compute_delta_x(flags: &FlagGrid, delta_x: &mut VecGrid, lambda: &RealGrid) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_obstacle(i, j, k) {
            if !flags.is_obstacle(i - 1, j, k) {
                let v = lambda.get(i, j, k) - lambda.get(i - 1, j, k);
                delta_x.get_mut(i, j, k).x = v;
            }
            if !flags.is_obstacle(i, j - 1, k) {
                let v = lambda.get(i, j, k) - lambda.get(i, j - 1, k);
                delta_x.get_mut(i, j, k).y = v;
            }
            if is3 && !flags.is_obstacle(i, j, k - 1) {
                let v = lambda.get(i, j, k) - lambda.get(i, j, k - 1);
                delta_x.get_mut(i, j, k).z = v;
            }
        }
    }
}

/// Upstream computeDeltaX.
pub fn compute_delta_x(delta_x: &mut VecGrid, lambda: &mut RealGrid, flags: &FlagGrid) {
    kn_remove_empty_lambdas(flags, lambda);
    kn_compute_delta_x(flags, delta_x, lambda);
}

fn clamp_vec3_componentwise(v: &mut Vec3, min: Vec3, max: Vec3) {
    if v.x > max.x { v.x = max.x; }
    if v.x < min.x { v.x = min.x; }
    if v.y > max.y { v.y = max.y; }
    if v.y < min.y { v.y = min.y; }
    if v.z > max.z { v.z = max.z; }
    if v.z < min.z { v.z = min.z; }
}

/// Upstream knMapLinearMACGridToVec3_Position kernel (pts).
pub fn kn_map_linear_mac_grid_to_vec3_position(parts: &mut BasicParticleSystem, _flags: &FlagGrid, delta_x: &VecGrid, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32, min: Vec3, max: Vec3, dt: Real) {
    for idx in 0..parts.size() as usize {
        if !parts.is_active(idx as i64) { continue; }
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        let dx = delta_x.mac_get_interpolated(parts.data[idx].pos);
        let mut np = parts.data[idx].pos + dx * dt;
        clamp_vec3_componentwise(&mut np, min, max);
        parts.data[idx].pos = np;
    }
}

/// Upstream mapMACToPartPositions.
pub fn map_mac_to_part_positions(flags: &FlagGrid, delta_x: &VecGrid, parts: &mut BasicParticleSystem, dt: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    let (sx, sy, sz) = (flags.get_size_x() as Real, flags.get_size_y() as Real, flags.get_size_z() as Real);
    let (min, max) = if flags.is_3d() {
        (Vec3::splat(1.001), Vec3::new(sx - 1.001, sy - 1.001, sz - 1.001))
    } else {
        (Vec3::new(1.001, 1.001, -10.001), Vec3::new(sx - 1.001, sy - 1.001, 10.001))
    };
    kn_map_linear_mac_grid_to_vec3_position(parts, flags, delta_x, ptype, exclude, min, max, dt);
}

fn shuffle_with_rand(v: &mut [i32], rand: &mut RandomStream) {
    for i in (1..v.len()).rev() {
        let j = (rand.get_real() * (i + 1) as Real) as usize;
        let j = j.min(i);
        v.swap(i, j);
    }
}

/// Upstream resampeOverfullCells (spelling as upstream).
pub fn resampe_overfull_cells(vel: &VecGrid, density: &mut RealGrid, index: &Grid<i32>, index_sys: &ParticleIndexSystem, part: &mut BasicParticleSystem, p_vel: &mut ParticleDataImpl<Vec3>, dt: Real) {
    let (sx, sy, sz, is3) = (density.get_size_x(), density.get_size_y(), density.get_size_z(), density.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let idxv = density.base().index(i, j, k) as usize;
        let dens_now = density.data()[idxv];
        if dens_now < -1.0 {
            let isys = density.base().index(i, j, k);
            let p_start = index.data()[isys as usize] as i64;
            let p_end = if index.is_in_bounds_idx(isys + 1) { index.data()[(isys + 1) as usize] as i64 } else { index_sys.size() };
            let n_parts = p_end - p_start;
            let mut n_cells_per_dir = if is3 {
                (n_parts as Real).cbrt().ceil() as i32
            } else {
                (n_parts as Real).sqrt().ceil() as i32
            };
            if n_cells_per_dir < 1 { n_cells_per_dir = 1; }
            let n_cells = if is3 { n_cells_per_dir * n_cells_per_dir * n_cells_per_dir } else { n_cells_per_dir * n_cells_per_dir };
            let mut cell_i = vec![0i32; n_cells as usize];
            let mut cell_j = vec![0i32; n_cells as usize];
            let mut cell_k = vec![0i32; n_cells as usize];
            for l in 0..n_cells_per_dir {
                if is3 {
                    for m in 0..n_cells_per_dir * n_cells_per_dir {
                        let at = (l * n_cells_per_dir * n_cells_per_dir + m) as usize;
                        cell_i[at] = l;
                        cell_j[at] = l;
                        cell_k[at] = l;
                    }
                } else {
                    for m in 0..n_cells_per_dir {
                        let at = (l * n_cells_per_dir + m) as usize;
                        cell_i[at] = l;
                        cell_j[at] = l;
                    }
                }
            }
            IDP_RAND.with(|rand| {
                let mut rand = rand.borrow_mut();
                shuffle_with_rand(&mut cell_i, &mut rand);
                shuffle_with_rand(&mut cell_j, &mut rand);
                if is3 {
                    shuffle_with_rand(&mut cell_k, &mut rand);
                }
            });
            let mut l = 0usize;
            let cell_pos = Vec3::new(i as Real, j as Real, k as Real);
            for p in p_start..p_end {
                let psrc = index_sys.data[p as usize].source_index as usize;
                let np = if is3 {
                    cell_pos + Vec3::new(
                        (cell_i[l] as Real + 0.5) / n_cells_per_dir as Real,
                        (cell_j[l] as Real + 0.5) / n_cells_per_dir as Real,
                        (cell_k[l] as Real + 0.5) / n_cells_per_dir as Real,
                    )
                } else {
                    cell_pos + Vec3::new(
                        (cell_i[l] as Real + 0.5) / n_cells_per_dir as Real,
                        (cell_j[l] as Real + 0.5) / n_cells_per_dir as Real,
                        0.0,
                    )
                };
                part.data[psrc].pos = np;
                p_vel.data[psrc] = vel.mac_get_interpolated(np);
                l += 1;
            }
            density.data_mut()[idxv] = -1.0;
        } else if dens_now < -0.5 {
            density.data_mut()[idxv] = -0.5;
        }
        if density.data()[idxv] > 0.5 {
            density.data_mut()[idxv] = 0.5;
        }
        density.data_mut()[idxv] /= dt;
    }
}

/// Upstream copyFlagsToFlags.
pub fn copy_flags_to_flags(source: &FlagGrid, target: &mut FlagGrid) {
    let (sx, sy, sz, is3) = (target.get_size_x(), target.get_size_y(), target.get_size_z(), target.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let v = *source.get(i, j, k);
        target.set(i, j, k, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::particle::{PdataReal, PdataVec3};
    use crate::vectorbase::Vec3i;

    fn border_obstacle_flags(size: Vec3i, fill: i32) -> FlagGrid {
        let mut f = FlagGrid::flag_new(size, true);
        f.set_const(fill);
        for k in 0..size.z { for j in 0..size.y { for i in 0..size.x {
            if i == 0 || j == 0 || k == 0 || i == size.x - 1 || j == size.y - 1 || k == size.z - 1 {
                f.set(i, j, k, TYPE_OBSTACLE);
            }
        } } }
        f
    }

    #[test] fn mark_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY);
        flags.set(4, 4, 4, TYPE_OBSTACLE);
        flags.set(5, 4, 4, TYPE_OBSTACLE);
        flags.set(3, 3, 3, TYPE_FLUID);
        let mut phi_obs = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            phi_obs.set(i, j, k, i as Real + 0.5 - 4.5);
        } } }
        let mut parts = BasicParticleSystem::basic_new();
        parts.add_particle(Vec3::new(4.5, 4.5, 4.5));
        parts.add_particle(Vec3::new(2.5, 2.5, 2.5));
        parts.add_particle(Vec3::new(5.5, 4.5, 4.5));
        let mut delta_x = VecGrid::mac_new(size, true);
        delta_x.set_const(Vec3::new(9.0, 9.0, 9.0));
        mark_fluid_and_boundary_cells(&parts, &mut flags, &mut delta_x, &phi_obs, None, 0);
        assert!(flags.is_fluid(2, 2, 2));
        assert!(flags.is_empty_cell(3, 3, 3) && !flags.is_fluid(3, 3, 3));
        assert!((delta_x[(4, 4, 4)].x + 0.01).abs() < 1e-6, "{}", delta_x[(4, 4, 4)].x);
        assert!((delta_x[(5, 4, 4)].x + 0.01).abs() < 1e-6);
        assert_eq!(delta_x[(6, 4, 4)], Vec3::ZERO);
        assert_eq!(delta_x[(2, 2, 2)], Vec3::ZERO);
    }

    #[test] fn map_mass_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = border_obstacle_flags(size, TYPE_FLUID);
        let mut parts = BasicParticleSystem::basic_new();
        for kk in 3..6 { for jj in 3..6 { for ii in 3..6 {
            parts.add_particle(Vec3::new(ii as Real + 0.5, jj as Real + 0.5, kk as Real + 0.5));
        } } }
        let source = PdataReal::from_data(vec![1.0; 27]);
        let phi_obs = RealGrid::new(size, true);
        let mut delta_x = VecGrid::mac_new(size, true);
        let mut density = RealGrid::new(size, true);
        map_mass_to_grid(&mut flags, &mut density, &parts, &source, &mut delta_x, &phi_obs, 0.1, 2.0, false);
        assert!((density[(4, 4, 4)] + 5.0).abs() < 1e-5, "{}", density[(4, 4, 4)]);
        // (5,4,4) has empty neighbors at x=6 -> surface reset to 0
        assert!((density[(5, 4, 4)] + 5.0).abs() < 1e-5, "{}", density[(5, 4, 4)]);
        assert_eq!(density[(0, 0, 0)], 0.0);
        assert!(flags.is_fluid(4, 4, 4));
        // no clamping variant
        let mut flags = border_obstacle_flags(size, TYPE_FLUID);
        let mut density = RealGrid::new(size, true);
        let mut delta_x = VecGrid::mac_new(size, true);
        map_mass_to_grid(&mut flags, &mut density, &parts, &source, &mut delta_x, &phi_obs, 0.1, 2.0, true);
        assert!((density[(4, 4, 4)] + 1.0).abs() < 1e-6, "{}", density[(4, 4, 4)]);
    }

    #[test] fn map_mass_surface_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = border_obstacle_flags(size, TYPE_FLUID);
        flags.set(5, 4, 4, TYPE_EMPTY);
        let mut parts = BasicParticleSystem::basic_new();
        parts.add_particle(Vec3::new(4.5, 4.5, 4.5));
        let source = PdataReal::from_data(vec![1.0]);
        let phi_obs = RealGrid::new(size, true);
        let mut delta_x = VecGrid::mac_new(size, true);
        let mut density = RealGrid::new(size, true);
        map_mass_to_grid(&mut flags, &mut density, &parts, &source, &mut delta_x, &phi_obs, 0.1, 0.125, false);
        // surface cell: density reset to 0 and flag cleared (after edge-neighbor compensation with upstream k-index bug)
        assert_eq!(density[(4, 4, 4)], 0.0);
        assert!(flags.is_empty_cell(4, 4, 4) && !flags.is_fluid(4, 4, 4));
    }

    #[test] fn delta_x_and_positions_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = border_obstacle_flags(size, TYPE_FLUID);
        flags.set(4, 4, 4, TYPE_EMPTY);
        let mut lambda = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            lambda.set(i, j, k, i as Real);
        } } }
        lambda.set(4, 4, 4, 9.0);
        let mut delta_x = VecGrid::mac_new(size, true);
        delta_x.set(0, 4, 4, Vec3::new(7.0, 7.0, 7.0));
        compute_delta_x(&mut delta_x, &mut lambda, &flags);
        assert_eq!(lambda[(4, 4, 4)], 0.0);
        assert_eq!(delta_x[(4, 4, 4)].x, -3.0);
        assert_eq!(delta_x[(5, 4, 4)].x, 5.0);
        assert_eq!(delta_x[(4, 4, 4)].y, -4.0);
        assert_eq!(delta_x[(0, 4, 4)], Vec3::new(7.0, 7.0, 7.0));
        // map positions with clamping
        let mut dx = VecGrid::mac_new(size, true);
        dx.set_const(Vec3::new(1.0, 0.0, 0.0));
        let mut parts = BasicParticleSystem::basic_new();
        parts.add_particle(Vec3::new(4.5, 4.5, 4.5));
        map_mac_to_part_positions(&flags, &dx, &mut parts, 0.1, None, 0);
        assert!(norm(parts.get_pos(0) - Vec3::new(4.6, 4.5, 4.5)) < 1e-6, "{:?}", parts.get_pos(0));
        dx.set_const(Vec3::new(-100.0, 0.0, 0.0));
        parts.set_pos(0, Vec3::new(1.05, 4.5, 4.5));
        map_mac_to_part_positions(&flags, &dx, &mut parts, 0.1, None, 0);
        assert_eq!(parts.get_pos(0).x, 1.001);
    }

    #[test] fn resample_and_copy_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut parts = BasicParticleSystem::basic_new();
        for n in 0..8 {
            parts.add_particle(Vec3::new(4.5, 4.5, 4.5 - n as Real * 0.01));
        }
        let flags = FlagGrid::flag_new(size, true);
        let mut index_sys = ParticleIndexSystem::new();
        let mut index = Grid::<i32>::new(size, true);
        crate::flip::grid_particle_index(&parts, &mut index_sys, &flags, &mut index, None);
        let mut vel = VecGrid::mac_new(size, true);
        vel.set_const(Vec3::new(3.0, 0.0, 0.0));
        let mut p_vel = PdataVec3::from_data(vec![Vec3::ZERO; 8]);
        let mut density = RealGrid::new(size, true);
        density.set(4, 4, 4, -2.0);
        density.set(2, 2, 2, -0.75);
        density.set(6, 6, 6, 0.9);
        resampe_overfull_cells(&vel, &mut density, &index, &index_sys, &mut parts, &mut p_vel, 0.25);
        for n in 0..8 {
            let p = parts.get_pos(n);
            assert!(p.x >= 4.0 && p.x < 5.0 && p.y >= 4.0 && p.y < 5.0 && p.z >= 4.0 && p.z < 5.0, "{:?}", p);
            assert_eq!(p_vel.data[n as usize], Vec3::new(3.0, 0.0, 0.0));
        }
        assert_eq!(density[(4, 4, 4)], -4.0);
        assert_eq!(density[(2, 2, 2)], -2.0);
        assert_eq!(density[(6, 6, 6)], 2.0);
        assert_eq!(density[(0, 0, 0)], 0.0);
        // copyFlagsToFlags
        let mut src = FlagGrid::flag_new(size, true);
        src.set_const(TYPE_FLUID);
        src.set(1, 2, 3, TYPE_OBSTACLE);
        let mut dst = FlagGrid::flag_new(size, true);
        copy_flags_to_flags(&src, &mut dst);
        assert_eq!(dst.data(), src.data());
    }
}