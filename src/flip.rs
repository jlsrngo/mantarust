//! Port of upstream source/plugin/flip.cpp (FLIP helpers).
//! Randomness uses a fresh RandomStream(9832) per call (upstream local
//! stream, same seeding behavior). Template helpers are concrete
//! Real/Vec3 versions. phi levelset grids are RealGrid here.

use crate::grid::{cell_type::*, FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::levelset::get_gradient;
use crate::matrixbase::Matrix3x3;
use crate::particle::{BasicParticleSystem, ParticleDataImpl, ParticleIndexSystem};
use crate::randomstream::RandomStream;
use crate::shapes::Shape;
use crate::vectorbase::{norm, norm_square, normalize, Real, Vec3, Vec3i, VECTOR_EPSILON};

fn trunc3(p: Vec3) -> Vec3i { Vec3i::new(p.x as i32, p.y as i32, p.z as i32) }

/// Upstream sampleFlagsWithParticles.
pub fn sample_flags_with_particles(flags: &FlagGrid, parts: &mut BasicParticleSystem, discretization: i32, randomness: Real) {
    let is3 = flags.is_3d();
    let jlen = randomness / discretization as Real;
    let disp = Vec3::splat(1.0 / discretization as Real);
    let mut rand = RandomStream::new(9832);
    let (sx, sy, sz) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if flags.is_obstacle(i, j, k) || !flags.is_fluid(i, j, k) { continue; }
        let pos = Vec3::new(i as Real, j as Real, k as Real);
        for dk in 0..if is3 { discretization } else { 1 } {
            for dj in 0..discretization {
                for di in 0..discretization {
                    let mut subpos = pos + disp * Vec3::new(0.5 + di as Real, 0.5 + dj as Real, 0.5 + dk as Real);
                    subpos += jlen * (Vec3::splat(1.0) - 2.0 * rand.get_vec3());
                    if !is3 { subpos.z = 0.5; }
                    parts.add_buffered(subpos, 0);
                }
            }
        }
    }
    parts.insert_buffered_particles();
}

/// Upstream sampleLevelsetWithParticles.
pub fn sample_levelset_with_particles(phi: &RealGrid, flags: &FlagGrid, parts: &mut BasicParticleSystem, discretization: i32, randomness: Real, reset: bool, refill_empty: bool, particle_flag: i32) {
    let is3 = phi.is_3d();
    let jlen = randomness / discretization as Real;
    let disp = Vec3::splat(1.0 / discretization as Real);
    let mut rand = RandomStream::new(9832);
    if reset {
        parts.clear();
        parts.do_compress();
    }
    let (sx, sy, sz) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if flags.is_obstacle(i, j, k) { continue; }
        if refill_empty && flags.is_fluid(i, j, k) { continue; }
        if *phi.get(i, j, k) < 1.733 {
            let pos = Vec3::new(i as Real, j as Real, k as Real);
            for dk in 0..if is3 { discretization } else { 1 } {
                for dj in 0..discretization {
                    for di in 0..discretization {
                        let mut subpos = pos + disp * Vec3::new(0.5 + di as Real, 0.5 + dj as Real, 0.5 + dk as Real);
                        subpos += jlen * (Vec3::splat(1.0) - 2.0 * rand.get_vec3());
                        if !is3 { subpos.z = 0.5; }
                        if phi.get_interpolated(subpos) > 0.0 { continue; }
                        if particle_flag < 0 { parts.add_buffered(subpos, 0); } else { parts.add_buffered(subpos, particle_flag); }
                    }
                }
            }
        }
    }
    parts.insert_buffered_particles();
}

/// Upstream sampleShapeWithParticles.
pub fn sample_shape_with_particles(shape: &dyn Shape, flags: &FlagGrid, parts: &mut BasicParticleSystem, discretization: i32, randomness: Real, reset: bool, refill_empty: bool, exclude: Option<&RealGrid>) {
    let is3 = flags.is_3d();
    let jlen = randomness / discretization as Real;
    let disp = Vec3::splat(1.0 / discretization as Real);
    let mut rand = RandomStream::new(9832);
    if reset {
        parts.clear();
        parts.do_compress();
    }
    let (sx, sy, sz) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if flags.is_obstacle(i, j, k) { continue; }
        if refill_empty && flags.is_fluid(i, j, k) { continue; }
        let pos = Vec3::new(i as Real, j as Real, k as Real);
        for dk in 0..if is3 { discretization } else { 1 } {
            for dj in 0..discretization {
                for di in 0..discretization {
                    let mut subpos = pos + disp * Vec3::new(0.5 + di as Real, 0.5 + dj as Real, 0.5 + dk as Real);
                    subpos += jlen * (Vec3::splat(1.0) - 2.0 * rand.get_vec3());
                    if !is3 { subpos.z = 0.5; }
                    if let Some(ex) = exclude { if ex.get_interpolated(subpos) <= 0.0 { continue; } }
                    if !shape.is_inside(subpos) { continue; }
                    parts.add_buffered(subpos, 0);
                }
            }
        }
    }
    parts.insert_buffered_particles();
}

fn kn_clear_fluid_flags(flags: &mut FlagGrid) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if flags.is_fluid(i, j, k) {
            let v = (*flags.get(i, j, k) | TYPE_EMPTY) & !TYPE_FLUID;
            *flags.get_mut(i, j, k) = v;
        }
    }
}
fn kn_set_nb_obstacle(nflags: &mut FlagGrid, flags: &FlagGrid, phi_obs: &RealGrid) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if *phi_obs.get(i, j, k) > 0.0 { continue; }
        if flags.is_empty_cell(i, j, k) {
            let mut set = false;
            if flags.is_fluid(i - 1, j, k) && *phi_obs.get(i + 1, j, k) <= 0.0 { set = true; }
            if flags.is_fluid(i + 1, j, k) && *phi_obs.get(i - 1, j, k) <= 0.0 { set = true; }
            if flags.is_fluid(i, j - 1, k) && *phi_obs.get(i, j + 1, k) <= 0.0 { set = true; }
            if flags.is_fluid(i, j + 1, k) && *phi_obs.get(i, j - 1, k) <= 0.0 { set = true; }
            if is3 {
                if flags.is_fluid(i, j, k - 1) && *phi_obs.get(i, j, k + 1) <= 0.0 { set = true; }
                if flags.is_fluid(i, j, k + 1) && *phi_obs.get(i, j, k - 1) <= 0.0 { set = true; }
            }
            if set {
                let v = (*flags.get(i, j, k) | TYPE_FLUID) & !TYPE_EMPTY;
                *nflags.get_mut(i, j, k) = v;
            }
        }
    }
}

/// Upstream markFluidCells.
pub fn mark_fluid_cells(parts: &BasicParticleSystem, flags: &mut FlagGrid, phi_obs: Option<&RealGrid>, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    kn_clear_fluid_flags(flags);
    for idx in 0..parts.size() {
        if !parts.is_active(idx) { continue; }
        if let Some(t) = ptype { if t.data[idx as usize] & exclude != 0 { continue; } }
        let p = trunc3(parts.get_pos(idx));
        if flags.is_in_bounds(p) && flags.is_empty_pos(p) {
            let v = (*flags.get_pos(p) | TYPE_FLUID) & !TYPE_EMPTY;
            *flags.get_pos_mut(p) = v;
        }
    }
    if let Some(phi_g) = phi_obs {
        let mut tmp = flags.clone();
        kn_set_nb_obstacle(&mut tmp, flags, phi_g);
        *flags = tmp;
    }
}

/// Upstream testInitGridWithPos (testing helper).
pub fn test_init_grid_with_pos(grid: &mut RealGrid) {
    let (sx, sy, sz, is3) = (grid.get_size_x(), grid.get_size_y(), grid.get_size_z(), grid.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        grid.set(i, j, k, norm(Vec3::new(i as Real, j as Real, k as Real)));
    }
}

/// Upstream calculateRadiusFactor.
pub fn calculate_radius_factor(grid: &RealGrid, factor: Real) -> Real {
    (if grid.is_3d() { (3.0f32).sqrt() } else { (2.0f32).sqrt() }) * (factor + 0.01)
}

/// Upstream adjustNumber.
pub fn adjust_number(parts: &mut BasicParticleSystem, vel: &VecGrid, flags: &FlagGrid, min_particles: i32, max_particles: i32, phi: &RealGrid, radius_factor: Real, narrow_band: Real, exclude: Option<&RealGrid>) {
    let surface_ls = -calculate_radius_factor(phi, radius_factor);
    let mut tmp = Grid::<i32>::new(vel.get_size(), vel.is_3d());
    for idx in 0..parts.size() {
        if !parts.is_active(idx) { continue; }
        let p = trunc3(parts.get_pos(idx));
        if !tmp.is_in_bounds(p) {
            let _ = parts.kill(idx);
            continue;
        }
        let phiv = phi.get_interpolated(parts.get_pos(idx));
        if phiv > 0.0 { let _ = parts.kill(idx); continue; }
        if narrow_band > 0.0 && phiv < -narrow_band { let _ = parts.kill(idx); continue; }
        let at_surface = phiv > surface_ls;
        let num = *tmp.get_pos(p);
        if num > max_particles && !at_surface {
            let _ = parts.kill(idx);
        } else {
            *tmp.get_pos_mut(p) = num + 1;
        }
    }
    let mut rand = RandomStream::new(9832);
    let (sx, sy, sz, is3) = (tmp.get_size_x(), tmp.get_size_y(), tmp.get_size_z(), tmp.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let cnt = *tmp.get(i, j, k);
        if *phi.get(i, j, k) > surface_ls { continue; }
        if narrow_band > 0.0 && *phi.get(i, j, k) < -narrow_band { continue; }
        if let Some(ex) = exclude { if *ex.get(i, j, k) < 0.0 { continue; } }
        if flags.is_fluid(i, j, k) && cnt < min_particles {
            for _m in cnt..min_particles {
                let pos = Vec3::new(i as Real, j as Real, k as Real) + rand.get_vec3();
                parts.add_buffered(pos, 0);
            }
        }
    }
    parts.do_compress();
    parts.insert_buffered_particles();
}

/// Upstream debugIntToReal.
pub fn debug_int_to_real(source: &Grid<i32>, dest: &mut RealGrid, factor: Real) {
    let (sx, sy, sz, is3) = (source.get_size_x(), source.get_size_y(), source.get_size_z(), source.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        dest.set(i, j, k, *source.get(i, j, k) as Real * factor);
    }
}

/// Upstream gridParticleIndex.
pub fn grid_particle_index(parts: &BasicParticleSystem, index_sys: &mut ParticleIndexSystem, flags: &FlagGrid, index: &mut Grid<i32>, counter_in: Option<&mut Grid<i32>>) {
    let _ = flags;
    let mut owned_counter = Grid::<i32>::new(index.get_size(), index.is_3d());
    let counter: &mut Grid<i32> = match counter_in {
        Some(c) => c,
        None => &mut owned_counter,
    };
    counter.clear();
    index.clear();
    let mut inactive = 0i64;
    for idx in 0..parts.size() {
        if parts.is_active(idx) {
            let p = trunc3(parts.get_pos(idx));
            if !index.is_in_bounds(p) { inactive += 1; continue; }
            *index.get_pos_mut(p) += 1;
        } else {
            inactive += 1;
        }
    }
    index_sys.resize_all(parts.size() - inactive);
    let mut idx = 0i64;
    let (sx, sy, sz, is3) = (index.get_size_x(), index.get_size_y(), index.get_size_z(), index.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let num = *index.get(i, j, k) as i64;
        index.set(i, j, k, idx as i32);
        idx += num;
    }
    for pidx in 0..parts.size() {
        if !parts.is_active(pidx) { continue; }
        let p = trunc3(parts.get_pos(pidx));
        if !index.is_in_bounds(p) { continue; }
        let slot = (*index.get_pos(p) + *counter.get_pos(p)) as usize;
        index_sys.data[slot].source_index = pidx;
        *counter.get_pos_mut(p) += 1;
    }
}

fn neighbor_range(index: &Grid<i32>, index_sys_size: i64, xj: i32, yj: i32, zj: i32, phi: &RealGrid) -> (i64, i64) {
    let isys = index.base().index(xj, yj, zj);
    let start = index.data()[isys as usize] as i64;
    let end = if phi.is_in_bounds_idx(isys + 1) { index.data()[(isys + 1) as usize] as i64 } else { index_sys_size };
    (start, end)
}

/// Upstream ComputeUnionLevelsetPindex kernel.
pub fn compute_union_levelset_pindex(index: &Grid<i32>, parts: &BasicParticleSystem, index_sys: &ParticleIndexSystem, phi: &mut RealGrid, radius: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    let (sx, sy, sz, is3) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d());
    let r = radius as i32 + 1;
    let rz = if is3 { r } else { 0 };
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let grid_pos = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5);
        let mut phiv = radius;
        for zj in k - rz..=k + rz {
            for yj in j - r..=j + r {
                for xj in i - r..=i + r {
                    if !phi.is_in_bounds(Vec3i::new(xj, yj, zj)) { continue; }
                    let (p_start, p_end) = neighbor_range(index, index_sys.size(), xj, yj, zj, phi);
                    for p in p_start..p_end {
                        let psrc = index_sys.data[p as usize].source_index;
                        if let Some(t) = ptype { if t.data[psrc as usize] & exclude != 0 { continue; } }
                        let ppos = parts.data[psrc as usize].pos;
                        phiv = phiv.min(norm(grid_pos - ppos) - radius);
                    }
                }
            }
        }
        phi.set(i, j, k, phiv);
    }
}

/// Upstream unionParticleLevelset.
pub fn union_particle_levelset(parts: &BasicParticleSystem, index_sys: &ParticleIndexSystem, _flags: &FlagGrid, index: &Grid<i32>, phi: &mut RealGrid, radius_factor: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    let radius = 0.5 * calculate_radius_factor(phi, radius_factor);
    compute_union_levelset_pindex(index, parts, index_sys, phi, radius, ptype, exclude);
    phi.set_bound(0.5, 0);
}

/// Upstream ComputeAveragedLevelsetWeight kernel.
pub fn compute_averaged_levelset_weight(parts: &BasicParticleSystem, index: &Grid<i32>, index_sys: &ParticleIndexSystem, phi: &mut RealGrid, radius: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32, save_pacc: Option<&mut VecGrid>, save_racc: Option<&mut RealGrid>) {
    let (sx, sy, sz, is3) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d());
    let sradius_inv = 1.0 / (4.0 * radius * radius);
    let r = radius as i32 + 1;
    let rz = if is3 { r } else { 0 };
    let mut save_pacc = save_pacc;
    let mut save_racc = save_racc;
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let grid_pos = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5);
        let mut phiv = radius;
        let (mut wacc, mut racc) = (0.0f32, 0.0f32);
        let mut pacc = Vec3::ZERO;
        for zj in k - rz..=k + rz {
            for yj in j - r..=j + r {
                for xj in i - r..=i + r {
                    if !phi.is_in_bounds(Vec3i::new(xj, yj, zj)) { continue; }
                    let (p_start, p_end) = neighbor_range(index, index_sys.size(), xj, yj, zj, phi);
                    for p in p_start..p_end {
                        let psrc = index_sys.data[p as usize].source_index;
                        if let Some(t) = ptype { if t.data[psrc as usize] & exclude != 0 { continue; } }
                        let ppos = parts.data[psrc as usize].pos;
                        let s = norm_square(grid_pos - ppos) * sradius_inv;
                        let w = (1.0 - s).max(0.0);
                        wacc += w;
                        racc += radius * w;
                        pacc += ppos * w;
                    }
                }
            }
        }
        if wacc > VECTOR_EPSILON {
            racc /= wacc;
            pacc /= wacc;
            phiv = norm(grid_pos - pacc) - racc;
            if let Some(sp) = save_pacc.as_deref_mut() { sp.set(i, j, k, pacc); }
            if let Some(sr) = save_racc.as_deref_mut() { sr.set(i, j, k, racc); }
        }
        phi.set(i, j, k, phiv);
    }
}

/// Upstream knSmoothGrid kernel (bnd=1).
pub fn kn_smooth_grid<T: Clone + Default + std::ops::Add<Output = T> + std::ops::Mul<Real, Output = T>>(me: &Grid<T>, tmp: &mut Grid<T>, factor: Real) {
    let (sx, sy, sz, is3) = (me.get_size_x(), me.get_size_y(), me.get_size_z(), me.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let mut val = me.get(i, j, k).clone() + me.get(i + 1, j, k).clone() + me.get(i - 1, j, k).clone()
            + me.get(i, j + 1, k).clone() + me.get(i, j - 1, k).clone();
        if is3 {
            val = val + me.get(i, j, k + 1).clone() + me.get(i, j, k - 1).clone();
        }
        tmp.set(i, j, k, val * factor);
    }
}

/// Upstream knSmoothGridNeg kernel (bnd=1).
pub fn kn_smooth_grid_neg<T: Clone + Default + PartialOrd + std::ops::Add<Output = T> + std::ops::Mul<Real, Output = T>>(me: &Grid<T>, tmp: &mut Grid<T>, factor: Real) {
    let (sx, sy, sz, is3) = (me.get_size_x(), me.get_size_y(), me.get_size_z(), me.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let mut val = me.get(i, j, k).clone() + me.get(i + 1, j, k).clone() + me.get(i - 1, j, k).clone()
            + me.get(i, j + 1, k).clone() + me.get(i, j - 1, k).clone();
        if is3 {
            val = val + me.get(i, j, k + 1).clone() + me.get(i, j, k - 1).clone();
        }
        val = val * factor;
        if val < *tmp.get(i, j, k) {
            tmp.set(i, j, k, val);
        } else {
            let v = me.get(i, j, k).clone();
            tmp.set(i, j, k, v);
        }
    }
}

fn smooth_levelset(phi: &mut RealGrid, smoothen: i32, smoothen_neg: i32) {
    let factor = 1.0 / (if phi.is_3d() { 7.0 } else { 5.0 });
    for i in 0..smoothen.max(smoothen_neg) {
        let mut tmp = RealGrid::new(phi.get_size(), phi.is_3d());
        if i < smoothen {
            kn_smooth_grid(phi, &mut tmp, factor);
            let _ = phi.swap(&mut tmp);
        }
        if i < smoothen_neg {
            kn_smooth_grid_neg(phi, &mut tmp, factor);
            let _ = phi.swap(&mut tmp);
        }
    }
}

/// Upstream averagedParticleLevelset (Zhu & Bridson).
pub fn averaged_particle_levelset(parts: &BasicParticleSystem, index_sys: &ParticleIndexSystem, _flags: &FlagGrid, index: &Grid<i32>, phi: &mut RealGrid, radius_factor: Real, smoothen: i32, smoothen_neg: i32, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    let radius = 0.5 * calculate_radius_factor(phi, radius_factor);
    compute_averaged_levelset_weight(parts, index, index_sys, phi, radius, ptype, exclude, None, None);
    smooth_levelset(phi, smoothen, smoothen_neg);
    phi.set_bound(0.5, 0);
}

/// Upstream correctLevelset kernel (bnd=1, Solenthaler et al. improvement).
pub fn correct_levelset(phi: &mut RealGrid, pacc: &VecGrid, racc: &RealGrid, radius: Real, t_low: Real, t_high: Real) {
    let (sx, sy, sz) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, phi.is_3d(), 1) {
        if *racc.get(i, j, k) <= VECTOR_EPSILON { continue; }
        let jac: Matrix3x3<Real> = Matrix3x3::new(
            0.5 * (pacc.get(i + 1, j, k).x - pacc.get(i - 1, j, k).x),
            0.5 * (pacc.get(i, j + 1, k).x - pacc.get(i, j - 1, k).x),
            0.5 * (pacc.get(i, j, k + 1).x - pacc.get(i, j, k - 1).x),
            0.5 * (pacc.get(i + 1, j, k).y - pacc.get(i - 1, j, k).y),
            0.5 * (pacc.get(i, j + 1, k).y - pacc.get(i, j - 1, k).y),
            0.5 * (pacc.get(i, j, k + 1).y - pacc.get(i, j, k - 1).y),
            0.5 * (pacc.get(i + 1, j, k).z - pacc.get(i - 1, j, k).z),
            0.5 * (pacc.get(i, j + 1, k).z - pacc.get(i, j - 1, k).z),
            0.5 * (pacc.get(i, j, k + 1).z - pacc.get(i, j, k - 1).z));
        let ev = jac.eigenvalues();
        let max_ev = ev.x.max(ev.y).max(ev.z);
        let mut correction = 1.0f32;
        if max_ev >= t_low {
            let t = (t_high - max_ev) / (t_high - t_low);
            correction = t * t * t - 3.0 * t * t + 3.0 * t;
        }
        correction = correction.clamp(0.0, 1.0);
        let grid_pos = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5);
        let corrected = norm(grid_pos - *pacc.get(i, j, k)) - racc.get(i, j, k) * correction;
        phi.set(i, j, k, if corrected > radius { radius } else { corrected });
    }
}

/// Upstream improvedParticleLevelset (Solenthaler et al.).
pub fn improved_particle_levelset(parts: &BasicParticleSystem, index_sys: &ParticleIndexSystem, flags: &FlagGrid, index: &Grid<i32>, phi: &mut RealGrid, radius_factor: Real, smoothen: i32, smoothen_neg: i32, t_low: Real, t_high: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    let size = flags.get_size();
    let mut save_pacc = VecGrid::new(size, flags.is_3d());
    let mut save_racc = RealGrid::new(size, flags.is_3d());
    let radius = 0.5 * calculate_radius_factor(phi, radius_factor);
    compute_averaged_levelset_weight(parts, index, index_sys, phi, radius, ptype, exclude, Some(&mut save_pacc), Some(&mut save_racc));
    correct_levelset(phi, &save_pacc, &save_racc, radius, t_low, t_high);
    smooth_levelset(phi, smoothen, smoothen_neg);
    phi.set_bound(0.5, 0);
}

/// Upstream knPushOutofObs kernel.
pub fn kn_push_outof_obs(parts: &mut BasicParticleSystem, flags: &FlagGrid, phi_obs: &RealGrid, shift: Real, thresh: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    for idx in 0..parts.size() {
        if !parts.is_active(idx) { continue; }
        if let Some(t) = ptype { if t.data[idx as usize] & exclude != 0 { continue; } }
        let pos = parts.get_pos(idx);
        let p = trunc3(pos);
        if !flags.is_in_bounds(p) { continue; }
        let v = phi_obs.get_interpolated(pos);
        if v < thresh {
            let mut grad = get_gradient(phi_obs, p.x, p.y, p.z);
            if normalize(&mut grad) < VECTOR_EPSILON { continue; }
            parts.set_pos(idx, pos + grad * (thresh - v + shift));
        }
    }
}
/// Upstream pushOutofObs wrapper.
pub fn push_outof_obs(parts: &mut BasicParticleSystem, flags: &FlagGrid, phi_obs: &RealGrid, shift: Real, thresh: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    kn_push_outof_obs(parts, flags, phi_obs, shift, thresh, ptype, exclude);
}

/// Upstream knSafeDivReal kernel (Real target).
pub fn kn_safe_div_real(me: &mut RealGrid, other: &RealGrid, cutoff: Real) {
    for idx in 0..me.len() {
        if other.data()[idx] < cutoff {
            me.data_mut()[idx] = 0.0;
        } else {
            let v = me.data()[idx];
            let d = other.data()[idx];
            me.data_mut()[idx] = if d != 0.0 { v / d } else { v };
        }
    }
}
/// Upstream knSafeDivReal kernel (Vec3 target, splat divisor).
pub fn kn_safe_div_real_vec3(me: &mut VecGrid, other: &RealGrid, cutoff: Real) {
    for idx in 0..me.len() {
        if other.data()[idx] < cutoff {
            me.data_mut()[idx] = Vec3::ZERO;
        } else {
            let v = me.data()[idx];
            let d = other.data()[idx];
            me.data_mut()[idx] = if d != 0.0 { v / d } else { v };
        }
    }
}

fn safe_divide_vec3(v: Vec3, d: Vec3) -> Vec3 {
    Vec3::new(
        if d.x != 0.0 { v.x / d.x } else { v.x },
        if d.y != 0.0 { v.y / d.y } else { v.y },
        if d.z != 0.0 { v.z / d.z } else { v.z },
    )
}

/// Upstream mapPartsToMAC.
pub fn map_parts_to_mac(flags: &FlagGrid, vel: &mut VecGrid, vel_old: &mut VecGrid, parts: &BasicParticleSystem, part_vel: &ParticleDataImpl<Vec3>, weight_in: Option<&mut VecGrid>, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    let _ = flags;
    let mut owned_weight = VecGrid::new(vel.get_size(), vel.is_3d());
    let weight: &mut VecGrid = match weight_in {
        Some(w) => w,
        None => &mut owned_weight,
    };
    weight.clear();
    vel.clear();
    for idx in 0..parts.size() as usize {
        if !parts.is_active(idx as i64) { continue; }
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        let pos = parts.get_pos(idx as i64);
        let pv = part_vel.data[idx];
        vel.mac_set_interpolated(pos, pv, weight.data_mut());
    }
    weight.stomp(&Vec3::splat(VECTOR_EPSILON));
    for idx in 0..vel.len() {
        let v = vel.data()[idx];
        let w = weight.data()[idx];
        vel.data_mut()[idx] = safe_divide_vec3(v, w);
    }
    let _ = vel_old.copy_from(vel, true);
}

/// Upstream mapPartsToGrid / mapPartsToGridVec3.
pub fn map_parts_to_grid(flags: &FlagGrid, target: &mut RealGrid, parts: &BasicParticleSystem, source: &ParticleDataImpl<Real>) {
    let _ = flags;
    let mut tmp = RealGrid::new(target.get_size(), target.is_3d());
    target.clear();
    for idx in 0..parts.size() as usize {
        if !parts.is_active(idx as i64) { continue; }
        let pos = parts.get_pos(idx as i64);
        let cv = source.data[idx];
        target.set_interpolated(pos, cv, &mut tmp);
    }
    kn_safe_div_real(target, &tmp, VECTOR_EPSILON);
}
pub fn map_parts_to_grid_vec3(flags: &FlagGrid, target: &mut VecGrid, parts: &BasicParticleSystem, source: &ParticleDataImpl<Vec3>) {
    let _ = flags;
    let mut tmp = RealGrid::new(target.get_size(), target.is_3d());
    target.clear();
    for idx in 0..parts.size() as usize {
        if !parts.is_active(idx as i64) { continue; }
        let pos = parts.get_pos(idx as i64);
        let cv = source.data[idx];
        target.set_interpolated(pos, cv, &mut tmp);
    }
    kn_safe_div_real_vec3(target, &tmp, VECTOR_EPSILON);
}

/// Upstream mapGridToParts / mapGridToPartsVec3.
pub fn map_grid_to_parts(source: &RealGrid, parts: &BasicParticleSystem, target: &mut ParticleDataImpl<Real>) {
    for idx in 0..parts.size() as usize {
        if !parts.is_active(idx as i64) { continue; }
        target.data[idx] = source.get_interpolated(parts.get_pos(idx as i64));
    }
}
pub fn map_grid_to_parts_vec3(source: &VecGrid, parts: &BasicParticleSystem, target: &mut ParticleDataImpl<Vec3>) {
    for idx in 0..parts.size() as usize {
        if !parts.is_active(idx as i64) { continue; }
        target.data[idx] = source.get_interpolated(parts.get_pos(idx as i64));
    }
}

/// Upstream mapMACToParts (PIC).
pub fn map_mac_to_parts(_flags: &FlagGrid, vel: &VecGrid, parts: &BasicParticleSystem, part_vel: &mut ParticleDataImpl<Vec3>, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    for idx in 0..parts.size() as usize {
        if !parts.is_active(idx as i64) { continue; }
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        part_vel.data[idx] = vel.mac_get_interpolated(parts.get_pos(idx as i64));
    }
}

/// Upstream flipVelocityUpdate (FLIP delta blend).
pub fn flip_velocity_update(_flags: &FlagGrid, vel: &VecGrid, vel_old: &VecGrid, parts: &BasicParticleSystem, part_vel: &mut ParticleDataImpl<Vec3>, flip_ratio: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    for idx in 0..parts.size() as usize {
        if !parts.is_active(idx as i64) { continue; }
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        let pos = parts.get_pos(idx as i64);
        let v = vel.mac_get_interpolated(pos);
        let delta = v - vel_old.mac_get_interpolated(pos);
        part_vel.data[idx] = flip_ratio * (part_vel.data[idx] + delta) + (1.0 - flip_ratio) * v;
    }
}

/// Upstream knCombineVels kernel.
pub fn kn_combine_vels(vel: &mut VecGrid, w: &VecGrid, combine_vel: &mut VecGrid, phi: Option<&RealGrid>, narrow_band: Real, thresh: Real) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let idx = vel.base().index(i, j, k) as usize;
        for c in 0..3 {
            if let Some(phi_g) = phi {
                let mut pos = Vec3::new(i as Real, j as Real, k as Real);
                pos[(c + 1) % 3] += 0.5;
                pos[(c + 2) % 3] += 0.5;
                if phi_g.get_interpolated(pos) < -narrow_band {
                    vel.data_mut()[idx][c] = 0.0;
                    continue;
                }
            }
            if w.data()[idx][c] > thresh {
                combine_vel.data_mut()[idx][c] = vel.data()[idx][c];
                vel.data_mut()[idx][c] = -1.0;
            } else {
                vel.data_mut()[idx][c] = 0.0;
            }
        }
    }
}
/// Upstream combineGridVel wrapper.
pub fn combine_grid_vel(vel: &mut VecGrid, weight: &VecGrid, combine_vel: &mut VecGrid, phi: Option<&RealGrid>, narrow_band: Real, thresh: Real) {
    kn_combine_vels(vel, weight, combine_vel, phi, narrow_band, thresh);
}

/// Upstream getLaplacian (PYTHON helper).
pub fn get_laplacian(laplacian: &mut RealGrid, grid: &RealGrid) {
    crate::commonkernels::laplace_op(laplacian, grid);
}
/// Upstream getCurvature (PYTHON helper).
pub fn get_curvature(curv: &mut RealGrid, grid: &RealGrid, h: Real) {
    crate::commonkernels::curvature_op(curv, grid, h);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    use crate::particle::{PdataReal, PdataVec3};
    use crate::shapes::SphereShape;

    #[test] fn sampling_and_marking() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.init_domain(1, "xXyYzZ", "", "", "", None);
        flags.fill_grid(TYPE_FLUID);
        let fluid_cells = flags.count_cells(TYPE_FLUID, 0, None);
        let mut parts = BasicParticleSystem::basic_new();
        sample_flags_with_particles(&flags, &mut parts, 2, 0.1);
        assert_eq!(parts.size(), fluid_cells as i64 * 8);
        let mut phi = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            let p = Vec3::new(i as Real + 0.5 - 4.5, j as Real + 0.5 - 4.5, k as Real + 0.5 - 4.5);
            phi.set(i, j, k, norm(p) - 2.0);
        } } }
        let mut parts2 = BasicParticleSystem::basic_new();
        sample_levelset_with_particles(&phi, &flags, &mut parts2, 2, 0.1, true, false, -1);
        assert!(parts2.size() > 0);
        for i in 0..parts2.size() {
            assert!(phi.get_interpolated(parts2.get_pos(i)) <= 1e-6);
        }
        let shp = SphereShape::new_unit(Vec3::new(4.5, 4.5, 4.5), 2.0);
        let mut parts3 = BasicParticleSystem::basic_new();
        sample_shape_with_particles(&shp, &flags, &mut parts3, 2, 0.0, false, false, None);
        for i in 0..parts3.size() {
            assert!(shp.is_inside(parts3.get_pos(i)));
        }
        let mut flags2 = FlagGrid::flag_new(size, true);
        flags2.set_const(TYPE_EMPTY);
        mark_fluid_cells(&parts2, &mut flags2, None, None, 0);
        assert!(flags2.count_cells(TYPE_FLUID, 0, None) > 0);
        assert!(flags2.is_fluid(4, 4, 4));
    }

    #[test] fn index_and_levelsets() {
        let size = Vec3i::new(9, 9, 9);
        let flags = FlagGrid::flag_new(size, true);
        let mut parts = BasicParticleSystem::basic_new();
        for i in 0..3 { parts.add_particle(Vec3::new(4.2 + i as Real * 0.1, 4.5, 4.5)); }
        parts.add_particle(Vec3::new(1.5, 1.5, 1.5));
        let mut index_sys = ParticleIndexSystem::new();
        let mut index = Grid::<i32>::new(size, true);
        grid_particle_index(&parts, &mut index_sys, &flags, &mut index, None);
        assert_eq!(index_sys.size(), 4);
        assert_eq!(index_sys.data[0].source_index, 3);
        assert_eq!(index_sys.data[1].source_index, 0);
        assert_eq!(index_sys.data[2].source_index, 1);
        assert_eq!(index_sys.data[3].source_index, 2);
        assert_eq!(index[(1, 1, 1)], 0);
        assert_eq!(index[(4, 4, 4)], 1);
        let mut phi = RealGrid::new(size, true);
        union_particle_levelset(&parts, &index_sys, &flags, &index, &mut phi, 1.0, None, 0);
        let radius = 0.5 * calculate_radius_factor(&phi, 1.0);
        assert!((phi[(4, 4, 4)] - (0.1 - radius)).abs() < 1e-5, "{}", phi[(4, 4, 4)]);
        assert!((phi[(6, 6, 6)] - radius).abs() < 1e-5, "{}", phi[(6, 6, 6)]);
        assert_eq!(phi[(8, 8, 8)], 0.5);
        let mut phi_raw = RealGrid::new(size, true);
        compute_averaged_levelset_weight(&parts, &index, &index_sys, &mut phi_raw, radius, None, 0, None, None);
        assert!((phi_raw[(4, 4, 4)] - (-0.6756)).abs() < 2e-3, "{}", phi_raw[(4, 4, 4)]);
        assert!((phi_raw[(6, 6, 6)] - radius).abs() < 1e-5, "{}", phi_raw[(6, 6, 6)]);
        let mut phi2 = phi.clone();
        averaged_particle_levelset(&parts, &index_sys, &flags, &index, &mut phi2, 1.0, 1, 1, None, 0);
        assert!(phi2[(4, 4, 4)] < 0.5);
        let mut phi3 = phi.clone();
        improved_particle_levelset(&parts, &index_sys, &flags, &index, &mut phi3, 1.0, 1, 1, 0.4, 3.5, None, 0);
        assert!(phi3.data().iter().all(|v| v.is_finite()));
    }

    #[test] fn exact_behaviors() {
        let size = Vec3i::new(9, 9, 9);
        let phi3 = RealGrid::new(size, true);
        let phi2 = RealGrid::new(Vec3i::new(9, 9, 1), false);
        assert!((calculate_radius_factor(&phi3, 1.0) - 3.0f32.sqrt() * 1.01).abs() < 1e-6);
        assert!((calculate_radius_factor(&phi2, 1.0) - 2.0f32.sqrt() * 1.01).abs() < 1e-6);
        let mut g = RealGrid::new(size, true);
        test_init_grid_with_pos(&mut g);
        assert_eq!(g[(3, 4, 0)], 5.0);
        let mut src_i = Grid::<i32>::new(size, true);
        src_i.set_const(4);
        let mut dst = RealGrid::new(size, true);
        debug_int_to_real(&src_i, &mut dst, 2.5);
        assert_eq!(dst[(4, 4, 4)], 10.0);
        let mut me = RealGrid::new(size, true);
        me.set_const(6.0);
        let mut other = RealGrid::new(size, true);
        other.set_const(2.0);
        kn_safe_div_real(&mut me, &other, VECTOR_EPSILON);
        assert_eq!(me[(4, 4, 4)], 3.0);
        let zero = RealGrid::new(size, true);
        kn_safe_div_real(&mut me, &zero, VECTOR_EPSILON);
        assert_eq!(me[(4, 4, 4)], 0.0);
        // pushOutofObs: linear phi_obs = x-4 through cell centers
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let mut phi_obs = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            phi_obs.set(i, j, k, i as Real + 0.5 - 4.0);
        } } }
        let mut parts = BasicParticleSystem::basic_new();
        parts.add_particle(Vec3::new(3.8, 4.5, 4.5));
        parts.add_particle(Vec3::new(5.0, 4.5, 4.5));
        push_outof_obs(&mut parts, &flags, &phi_obs, 0.0, 0.0, None, 0);
        assert!((parts.get_pos(0).x - 4.0).abs() < 1e-4, "{:?}", parts.get_pos(0));
        assert_eq!(parts.get_pos(1), Vec3::new(5.0, 4.5, 4.5));
        // adjustNumber: excess deep particles and outside particles killed
        let mut phi = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            let p = Vec3::new(i as Real + 0.5 - 4.5, j as Real + 0.5 - 4.5, k as Real + 0.5 - 4.5);
            phi.set(i, j, k, norm(p) - 2.0);
        } } }
        let vel = VecGrid::mac_new(size, true);
        let mut parts2 = BasicParticleSystem::basic_new();
        for _ in 0..3 { parts2.add_particle(Vec3::new(4.5, 4.5, 4.5)); }
        parts2.add_particle(Vec3::new(8.0, 4.5, 4.5));
        adjust_number(&mut parts2, &vel, &flags, 0, 0, &phi, 1.0, -1.0, None);
        assert_eq!(parts2.size(), 1);
        assert_eq!(parts2.get_pos(0), Vec3::new(4.5, 4.5, 4.5));
    }

    #[test] fn transfers() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let mut parts = BasicParticleSystem::basic_new();
        parts.add_particle(Vec3::new(4.5, 4.5, 4.5));
        let mut pvel = PdataVec3::from_data(vec![Vec3::new(2.0, 0.0, 0.0)]);
        let mut vel = VecGrid::mac_new(size, true);
        let mut vel_old = VecGrid::mac_new(size, true);
        map_parts_to_mac(&flags, &mut vel, &mut vel_old, &parts, &pvel, None, None, 0);
        assert!((vel[(4, 4, 4)].x - 2.0).abs() < 1e-4, "{:?}", vel[(4, 4, 4)]);
        assert_eq!(vel_old.data(), vel.data());
        let mut vel_new = VecGrid::mac_new(size, true);
        vel_new.set_const(Vec3::new(1.0, 0.0, 0.0));
        flip_velocity_update(&flags, &vel_new, &vel_old, &parts, &mut pvel, 1.0, None, 0);
        assert!((pvel.data[0].x - 1.0).abs() < 0.1, "{:?}", pvel.data[0]);
        assert!(pvel.data[0].y.abs() < 0.1 && pvel.data[0].z.abs() < 0.1);
        let mut target = RealGrid::new(size, true);
        let mut src = PdataReal::from_data(vec![3.0]);
        map_parts_to_grid(&flags, &mut target, &parts, &src);
        assert!((target[(4, 4, 4)] - 3.0).abs() < 1e-4, "{}", target[(4, 4, 4)]);
        assert_eq!(target[(5, 4, 4)], 0.0);
        assert!((src.data[0] - 3.0).abs() < 1e-4);
        map_grid_to_parts(&target, &parts, &mut src);
        assert!(src.data[0] > 0.0);
        let mut w = VecGrid::new(size, true);
        w.set_const(Vec3::splat(1.0));
        let mut comb = VecGrid::mac_new(size, true);
        let mut vel2 = VecGrid::mac_new(size, true);
        vel2.set_const(Vec3::new(5.0, 0.0, 0.0));
        combine_grid_vel(&mut vel2, &w, &mut comb, None, 0.0, 0.0);
        assert_eq!(comb[(4, 4, 4)].x, 5.0);
        assert_eq!(vel2[(4, 4, 4)].x, -1.0);
    }
}