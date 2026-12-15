//! Port of upstream source/plugin/secondaryparticles.cpp.
//! Deviations: dt/dx explicit (upstream solver parent); invalid mode
//! returns Error (upstream throws); debugGridInfo drops frame number
//! and returns stats; sample kernels' static RandomStream(9832)s are
//! thread_locals; pdata vectors are grown on demand when spawning.

use crate::commonkernels::gradient_op;
use crate::general::Error;
use crate::grid::{cell_type::*, FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::particle::{BasicParticleSystem, ParticleDataImpl, PartLike, PSPRAY, PBUBBLE, PFOAM, PTRACER};
use crate::randomstream::RandomStream;
use crate::vectorbase::{cross, norm, norm_square, normalize, Real, Vec3, Vec3i};
use std::cell::RefCell;

thread_local! {
    static RAND_SINGLE: RefCell<RandomStream> = RefCell::new(RandomStream::new(9832));
    static RAND_MULTI: RefCell<RandomStream> = RefCell::new(RandomStream::new(9832));
}

fn normalized(mut v: Vec3) -> Vec3 { normalize(&mut v); v }
fn trunc3(p: Vec3) -> Vec3i { Vec3i::new(p.x as i32, p.y as i32, p.z as i32) }

/// Upstream clampPotential.
pub fn clamp_potential(potential: Real, tau_min: Real, tau_max: Real) -> Real {
    (potential.min(tau_max) - potential.min(tau_min)) / (tau_max - tau_min)
}

/// Upstream cubicSpline.
pub fn cubic_spline(h: Real, l: Real, dim: i32) -> Real {
    let (h2, h3) = (h * h, h * h * h);
    let c = [
        2.0 / (3.0 * h),
        10.0 / (7.0 * core::f32::consts::PI * h2),
        1.0 / (core::f32::consts::PI * h3),
    ];
    let q = l / h;
    let cc = c[(dim - 1) as usize];
    if q < 1.0 {
        cc * (1.0 - 1.5 * q * q + 0.75 * q * q * q)
    } else if q < 2.0 {
        let t = 2.0 - q;
        cc * 0.25 * t * t * t
    } else {
        0.0
    }
}

/// Upstream knFlipComputeSecondaryParticlePotentials kernel (bnd=radius).
#[allow(clippy::too_many_arguments)]
pub fn kn_flip_compute_secondary_particle_potentials(pot_ta: &mut RealGrid, pot_wc: &mut RealGrid, pot_ke: &mut RealGrid, neighbor_ratio: &mut RealGrid, flags: &FlagGrid, v: &VecGrid, normal: &VecGrid, radius: i32, tau_min_ta: Real, tau_max_ta: Real, tau_min_wc: Real, tau_max_wc: Real, tau_min_ke: Real, tau_max_ke: Real, scale_from_manta: Real, itype: i32, jtype: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    let h = if pot_ta.is_3d() { 1.732 * radius as Real } else { 1.414 * radius as Real };
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, radius) {
        if *flags.get(i, j, k) & itype == 0 { continue; }
        let xi = Vec3::new(i as Real, j as Real, k as Real) * scale_from_manta;
        let vi = v.get_centered(i, j, k) * scale_from_manta;
        let ni = normalized(*normal.get(i, j, k));
        let (mut vdiff, mut kappa) = (0.0f32, 0.0f32);
        let (mut count_fluid, mut count_max_fluid) = (0i32, 0i32);
        for x in i - radius..=i + radius {
            for y in j - radius..=j + radius {
                for z in k - radius..=k + radius {
                    if (x == i && y == j && z == k) || !flags.is_in_bounds_bnd(Vec3i::new(x, y, z), 1) || (*flags.get(x, y, z) & jtype) != 0 { continue; }
                    if *flags.get(x, y, z) & itype != 0 {
                        count_fluid += 1;
                        count_max_fluid += 1;
                    } else {
                        count_max_fluid += 1;
                    }
                    let xj = Vec3::new(x as Real, y as Real, z as Real) * scale_from_manta;
                    let vj = v.get_centered(x, y, z) * scale_from_manta;
                    let nj = normalized(*normal.get(x, y, z));
                    let xij = xi - xj;
                    let vij = vi - vj;
                    vdiff += norm(vij) * (1.0 - crate::vectorbase::dot(normalized(vij), normalized(xij))) * (1.0 - norm(xij) / h);
                    if crate::vectorbase::dot(normalized(xij), ni) < 0.0 {
                        kappa += (1.0 - crate::vectorbase::dot(ni, nj)) * (1.0 - norm(xij) / h);
                    }
                }
            }
        }
        neighbor_ratio.set(i, j, k, count_fluid as Real / count_max_fluid as Real);
        pot_ta.set(i, j, k, clamp_potential(vdiff, tau_min_ta, tau_max_ta));
        if crate::vectorbase::dot(normalized(vi), ni) >= 0.6 {
            pot_wc.set(i, j, k, clamp_potential(kappa, tau_min_wc, tau_max_wc));
        } else {
            pot_wc.set(i, j, k, 0.0);
        }
        let ek = 0.5 * 125.0 * norm_square(vi);
        pot_ke.set(i, j, k, clamp_potential(ek, tau_min_ke, tau_max_ke));
    }
}

/// Upstream flipComputeSecondaryParticlePotentials.
#[allow(clippy::too_many_arguments)]
pub fn flip_compute_secondary_particle_potentials(pot_ta: &mut RealGrid, pot_wc: &mut RealGrid, pot_ke: &mut RealGrid, neighbor_ratio: &mut RealGrid, flags: &FlagGrid, v: &VecGrid, normal: &mut VecGrid, phi: &RealGrid, radius: i32, tau_min_ta: Real, tau_max_ta: Real, tau_min_wc: Real, tau_max_wc: Real, tau_min_ke: Real, tau_max_ke: Real, scale_from_manta: Real, itype: i32, jtype: i32) {
    pot_ta.clear();
    pot_wc.clear();
    pot_ke.clear();
    neighbor_ratio.clear();
    gradient_op(normal, phi);
    kn_flip_compute_secondary_particle_potentials(pot_ta, pot_wc, pot_ke, neighbor_ratio, flags, v, normal, radius, tau_min_ta, tau_max_ta, tau_min_wc, tau_max_wc, tau_min_ke, tau_max_ke, scale_from_manta, itype, jtype);
}

fn ensure_len<T: Default>(pd: &mut ParticleDataImpl<T>, idx: usize) {
    while pd.data.len() <= idx {
        pd.data.push(T::default());
    }
}

/// Upstream knFlipSampleSecondaryParticlesMoreCylinders kernel.
#[allow(clippy::too_many_arguments)]
pub fn kn_flip_sample_secondary_particles_more_cylinders(flags: &FlagGrid, v: &VecGrid, pts_sec: &mut BasicParticleSystem, v_sec: &mut ParticleDataImpl<Vec3>, l_sec: &mut ParticleDataImpl<Real>, l_min: Real, l_max: Real, pot_ta: &RealGrid, pot_wc: &RealGrid, pot_ke: &RealGrid, neighbor_ratio: &RealGrid, c_s: Real, c_b: Real, k_ta: Real, k_wc: Real, dt: Real, itype: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    let radius = 0.25f32;
    RAND_MULTI.with(|rand| {
        let mut rand = rand.borrow_mut();
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            if *flags.get(i, j, k) & itype == 0 { continue; }
            let mut x = i as Real - radius;
            while x <= i as Real + radius {
                let mut y = j as Real - radius;
                while y <= j as Real + radius {
                    let mut z = k as Real - radius;
                    while z <= k as Real + radius {
                        let xi = Vec3::new(x, y, z);
                        let ke = pot_ke.get_interpolated(xi);
                        let ta = pot_ta.get_interpolated(xi);
                        let wc = pot_wc.get_interpolated(xi);
                        let n = (ke * (k_ta * ta + k_wc * wc) * dt) as i32;
                        if n != 0 {
                            let vi = v.mac_get_interpolated(xi);
                            let dir = vi * dt;
                            let e1 = normalized(Vec3::new(dir.z, 0.0, -dir.x));
                            let e2 = normalized(cross(e1, dir));
                            for _di in 0..n {
                                let r = radius * rand.get_real().sqrt();
                                let theta = rand.get_real() * 2.0 * core::f32::consts::PI;
                                let hh = rand.get_real() * norm(vi * dt);
                                let off = e1 * (r * theta.cos()) + e2 * (r * theta.sin());
                                let mut xd = xi + off + normalized(vi) * hh;
                                if !is3 { xd.z = 0.0; }
                                let idx = pts_sec.add_particle(xd) as usize;
                                ensure_len(v_sec, idx);
                                ensure_len(l_sec, idx);
                                v_sec.data[idx] = off + vi;
                                let temp = (ke + ta + wc) / 3.0;
                                l_sec.data[idx] = (l_max - l_min) * temp + l_min + rand.get_real() * 0.1;
                                let nr = *neighbor_ratio.get(i, j, k);
                                let flag = if nr < c_s { PSPRAY } else if nr > c_b { PBUBBLE } else { PFOAM };
                                pts_sec.set_status(idx as i64, flag);
                            }
                        }
                        z += 2.0 * radius;
                    }
                    y += 2.0 * radius;
                }
                x += 2.0 * radius;
            }
        }
    });
}

/// Upstream knFlipSampleSecondaryParticles kernel.
#[allow(clippy::too_many_arguments)]
pub fn kn_flip_sample_secondary_particles(flags: &FlagGrid, v: &VecGrid, pts_sec: &mut BasicParticleSystem, v_sec: &mut ParticleDataImpl<Vec3>, l_sec: &mut ParticleDataImpl<Real>, l_min: Real, l_max: Real, pot_ta: &RealGrid, pot_wc: &RealGrid, pot_ke: &RealGrid, neighbor_ratio: &RealGrid, c_s: Real, c_b: Real, k_ta: Real, k_wc: Real, dt: Real, itype: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    RAND_SINGLE.with(|rand| {
        let mut rand = rand.borrow_mut();
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            if *flags.get(i, j, k) & itype == 0 { continue; }
            let ke = *pot_ke.get(i, j, k);
            let ta = *pot_ta.get(i, j, k);
            let wc = *pot_wc.get(i, j, k);
            let n = (ke * (k_ta * ta + k_wc * wc) * dt) as i32;
            if n == 0 { continue; }
            let xi = Vec3::new(i as Real, j as Real, k as Real) + rand.get_vec3();
            let vi = v.mac_get_interpolated(xi);
            let dir = vi * dt;
            let e1 = normalized(Vec3::new(dir.z, 0.0, -dir.x));
            let e2 = normalized(cross(e1, dir));
            for _di in 0..n {
                let r = 0.5 * rand.get_real().sqrt();
                let theta = rand.get_real() * 2.0 * core::f32::consts::PI;
                let hh = rand.get_real() * norm(vi * dt);
                let off = e1 * (r * theta.cos()) + e2 * (r * theta.sin());
                let mut xd = xi + off + normalized(vi) * hh;
                if !is3 { xd.z = 0.0; }
                let idx = pts_sec.add_particle(xd) as usize;
                ensure_len(v_sec, idx);
                ensure_len(l_sec, idx);
                v_sec.data[idx] = off + vi;
                let temp = (ke + ta + wc) / 3.0;
                l_sec.data[idx] = (l_max - l_min) * temp + l_min + rand.get_real() * 0.1;
                let nr = *neighbor_ratio.get(i, j, k);
                let flag = if nr < c_s { PSPRAY } else if nr > c_b { PBUBBLE } else { PFOAM };
                pts_sec.set_status(idx as i64, flag);
            }
        }
    });
}

/// Upstream flipSampleSecondaryParticles (dt explicit, must be > 0).
#[allow(clippy::too_many_arguments)]
pub fn flip_sample_secondary_particles(mode: &str, flags: &FlagGrid, v: &VecGrid, pts_sec: &mut BasicParticleSystem, v_sec: &mut ParticleDataImpl<Vec3>, l_sec: &mut ParticleDataImpl<Real>, l_min: Real, l_max: Real, pot_ta: &RealGrid, pot_wc: &RealGrid, pot_ke: &RealGrid, neighbor_ratio: &RealGrid, c_s: Real, c_b: Real, k_ta: Real, k_wc: Real, dt: Real, itype: i32) -> Result<(), Error> {
    if mode == "single" {
        kn_flip_sample_secondary_particles(flags, v, pts_sec, v_sec, l_sec, l_min, l_max, pot_ta, pot_wc, pot_ke, neighbor_ratio, c_s, c_b, k_ta, k_wc, dt, itype);
    } else if mode == "multiple" {
        kn_flip_sample_secondary_particles_more_cylinders(flags, v, pts_sec, v_sec, l_sec, l_min, l_max, pot_ta, pot_wc, pot_ke, neighbor_ratio, c_s, c_b, k_ta, k_wc, dt, itype);
    } else {
        return Err(Error::new("Unknown mode: use \"single\" or \\\"multiple\\\" instead!"));
    }
    Ok(())
}

fn antitunnel_kill(parts: &mut BasicParticleSystem, flags: &FlagGrid, idx: usize, pos: Vec3, vel: Vec3, dt: Real, antitunneling: i32) -> bool {
    for ct in 1..antitunneling {
        let tp = trunc3(pos + vel * (ct as Real * (1.0 / antitunneling as Real) * dt));
        if !flags.is_in_bounds(tp) || (*flags.get_pos(tp) & TYPE_OBSTACLE) != 0 {
            let _ = parts.kill(idx as i64);
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn set_branch_flag(parts: &mut BasicParticleSystem, idx: usize, on: i32, off1: i32, off2: i32) {
    let cur = parts.data[idx].flag_part();
    parts.set_status(idx as i64, (cur | on) & !(off1 | off2));
}

/// Upstream knFlipUpdateSecondaryParticlesLinear kernel (pts).
#[allow(clippy::too_many_arguments)]
pub fn kn_flip_update_secondary_particles_linear(pts_sec: &mut BasicParticleSystem, v_sec: &mut ParticleDataImpl<Vec3>, l_sec: &mut ParticleDataImpl<Real>, f_sec: &ParticleDataImpl<Vec3>, flags: &FlagGrid, v: &VecGrid, neighbor_ratio: &RealGrid, gravity: Vec3, k_b: Real, k_d: Real, c_s: Real, c_b: Real, dt: Real, exclude: i32, antitunneling: i32) {
    for idx in 0..pts_sec.size() as usize {
        if !pts_sec.is_active(idx as i64) || pts_sec.data[idx].flag_part() & exclude != 0 { continue; }
        let pos = pts_sec.data[idx].pos;
        let gp = trunc3(pos);
        if !flags.is_in_bounds_vec3(pos, 0) {
            let _ = pts_sec.kill(idx as i64);
            continue;
        }
        let nr = *neighbor_ratio.get_pos(gp);
        let mut killed = false;
        if nr < c_s {
            set_branch_flag(pts_sec, idx, PSPRAY, PBUBBLE, PFOAM);
            v_sec.data[idx] += (f_sec.data[idx] + gravity) * dt;
            killed = antitunnel_kill(pts_sec, flags, idx, pos, v_sec.data[idx], dt, antitunneling);
            if !killed {
                let np = pos + v_sec.data[idx] * dt;
                pts_sec.data[idx].pos = np;
            }
        } else if nr > c_b {
            set_branch_flag(pts_sec, idx, PBUBBLE, PSPRAY, PFOAM);
            let vj = (v.mac_get_interpolated(pos) - v_sec.data[idx]) / dt;
            v_sec.data[idx] += (gravity * (-k_b) + vj * k_d) * dt;
            killed = antitunnel_kill(pts_sec, flags, idx, pos, v_sec.data[idx], dt, antitunneling);
            if !killed {
                let np = pos + v_sec.data[idx] * dt;
                pts_sec.data[idx].pos = np;
            }
        } else {
            set_branch_flag(pts_sec, idx, PFOAM, PBUBBLE, PSPRAY);
            let vj = v.mac_get_interpolated(pos);
            killed = antitunnel_kill(pts_sec, flags, idx, pos, vj, dt, antitunneling);
            if !killed {
                let nv = v.mac_get_interpolated(pos);
                pts_sec.data[idx].pos = pos + nv * dt;
            }
        }
        if killed { continue; }
        l_sec.data[idx] -= dt;
        if l_sec.data[idx] <= 0.0 {
            let _ = pts_sec.kill(idx as i64);
        }
    }
}

/// Upstream knFlipUpdateSecondaryParticlesCubic kernel (pts).
#[allow(clippy::too_many_arguments)]
pub fn kn_flip_update_secondary_particles_cubic(pts_sec: &mut BasicParticleSystem, v_sec: &mut ParticleDataImpl<Vec3>, l_sec: &mut ParticleDataImpl<Real>, f_sec: &ParticleDataImpl<Vec3>, flags: &FlagGrid, v: &VecGrid, neighbor_ratio: &RealGrid, radius: i32, gravity: Vec3, k_b: Real, k_d: Real, c_s: Real, c_b: Real, dt: Real, exclude: i32, antitunneling: i32, itype: i32) {
    let is3 = flags.is_3d();
    for idx in 0..pts_sec.size() as usize {
        if !pts_sec.is_active(idx as i64) || pts_sec.data[idx].flag_part() & exclude != 0 { continue; }
        let pos = pts_sec.data[idx].pos;
        let gp = trunc3(pos);
        if !flags.is_in_bounds_vec3(pos, 0) {
            let _ = pts_sec.kill(idx as i64);
            continue;
        }
        let (i, j, k) = (gp.x, gp.y, gp.z);
        let nr = *neighbor_ratio.get_pos(gp);
        let weighted_avg = |pts_ref: &BasicParticleSystem| -> Vec3 {
            let _ = pts_ref;
            let (mut num, mut den) = (Vec3::ZERO, 0.0f32);
            for x in i - radius..=i + radius {
                for y in j - radius..=j + radius {
                    for z in k - radius..=k + radius {
                        let xj = Vec3i::new(x, y, z);
                        if (x == i && y == j && z == k) || !flags.is_in_bounds(xj) { continue; }
                        if *flags.get_pos(xj) & itype == 0 { continue; }
                        let len_xij = norm(pos - Vec3::new(x as Real, y as Real, z as Real));
                        let dim = if is3 { 3 } else { 2 };
                        let dist = if is3 { 1.732 } else { 1.414 };
                        let weight = cubic_spline(radius as Real * dist, len_xij, dim);
                        num += v.get_centered(x, y, z) * weight;
                        den += weight;
                    }
                }
            }
            num / den
        };
        let mut killed = false;
        if nr < c_s {
            set_branch_flag(pts_sec, idx, PSPRAY, PBUBBLE, PFOAM);
            v_sec.data[idx] += (f_sec.data[idx] + gravity) * dt;
            killed = antitunnel_kill(pts_sec, flags, idx, pos, v_sec.data[idx], dt, antitunneling);
            if !killed {
                pts_sec.data[idx].pos = pos + v_sec.data[idx] * dt;
            }
        } else if nr > c_b {
            set_branch_flag(pts_sec, idx, PBUBBLE, PSPRAY, PFOAM);
            let avg = weighted_avg(pts_sec);
            let temp = (avg - v_sec.data[idx]) / dt;
            v_sec.data[idx] += (gravity * (-k_b) + temp * k_d) * dt;
            killed = antitunnel_kill(pts_sec, flags, idx, pos, v_sec.data[idx], dt, antitunneling);
            if !killed {
                pts_sec.data[idx].pos = pos + v_sec.data[idx] * dt;
            }
        } else {
            set_branch_flag(pts_sec, idx, PFOAM, PBUBBLE, PSPRAY);
            let avg = weighted_avg(pts_sec);
            killed = antitunnel_kill(pts_sec, flags, idx, pos, avg, dt, antitunneling);
            if !killed {
                pts_sec.data[idx].pos = pos + avg * dt;
            }
        }
        if killed { continue; }
        l_sec.data[idx] -= dt;
        if l_sec.data[idx] <= 0.0 {
            let _ = pts_sec.kill(idx as i64);
        }
    }
}

/// Upstream flipUpdateSecondaryParticles (dt/dx explicit; scale=true divides gravity by dx).
#[allow(clippy::too_many_arguments)]
pub fn flip_update_secondary_particles(mode: &str, pts_sec: &mut BasicParticleSystem, v_sec: &mut ParticleDataImpl<Vec3>, l_sec: &mut ParticleDataImpl<Real>, f_sec: &ParticleDataImpl<Vec3>, flags: &FlagGrid, v: &VecGrid, neighbor_ratio: &RealGrid, radius: i32, gravity: Vec3, k_b: Real, k_d: Real, c_s: Real, c_b: Real, dt: Real, scale: bool, dx: Real, exclude: i32, antitunneling: i32, itype: i32) -> Result<(), Error> {
    let grid_scale = if scale { dx } else { 1.0 };
    let g = gravity / grid_scale;
    if mode == "linear" {
        kn_flip_update_secondary_particles_linear(pts_sec, v_sec, l_sec, f_sec, flags, v, neighbor_ratio, g, k_b, k_d, c_s, c_b, dt, exclude, antitunneling);
    } else if mode == "cubic" {
        kn_flip_update_secondary_particles_cubic(pts_sec, v_sec, l_sec, f_sec, flags, v, neighbor_ratio, radius, g, k_b, k_d, c_s, c_b, dt, exclude, antitunneling, itype);
    } else {
        return Err(Error::new("Unknown mode: use \"linear\" or \"cubic\" instead!"));
    }
    pts_sec.do_compress();
    Ok(())
}

/// Upstream knFlipDeleteParticlesInObstacle kernel (pts).
pub fn kn_flip_delete_particles_in_obstacle(pts: &mut BasicParticleSystem, flags: &FlagGrid) {
    for idx in 0..pts.size() as usize {
        if !pts.is_active(idx as i64) { continue; }
        let xi = pts.data[idx].pos;
        let xidx = trunc3(xi);
        if !flags.is_in_bounds(xidx) {
            let _ = pts.kill(idx as i64);
            continue;
        }
        let gi = flags.base().index(xidx.x, xidx.y, xidx.z);
        if flags.is_obstacle_idx(gi) || flags.is_outflow_idx(gi) {
            let _ = pts.kill(idx as i64);
        }
    }
}
/// Upstream flipDeleteParticlesInObstacle.
pub fn flip_delete_particles_in_obstacle(pts: &mut BasicParticleSystem, flags: &FlagGrid) {
    kn_flip_delete_particles_in_obstacle(pts, flags);
    pts.do_compress();
}

/// Upstream debugGridInfo stats (frame number dropped; printed via debMsg).
#[derive(Debug, Default)]
pub struct GridInfo {
    pub count_fluid: i32,
    pub count_larger_zero: i32,
    pub sum: Real,
    pub avg: Real,
    pub avg_larger_zero: Real,
    pub max: Real,
}
pub fn debug_grid_info(flags: &FlagGrid, grid: &RealGrid, name: &str, itype: i32) -> GridInfo {
    let mut info = GridInfo::default();
    let (sx, sy, sz, is3) = (grid.get_size_x(), grid.get_size_y(), grid.get_size_z(), grid.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if *flags.get(i, j, k) & itype == 0 { continue; }
        info.count_fluid += 1;
        let gv = *grid.get(i, j, k);
        if gv > 0.0 { info.count_larger_zero += 1; }
        info.sum += gv;
        if gv > info.max { info.max = gv; }
    }
    info.avg = info.sum / (info.count_fluid as Real).max(1.0);
    // upstream divides total sum (not positive sum) here — kept faithful
    info.avg_larger_zero = info.sum / (info.count_larger_zero as Real).max(1.0);
    crate::deb_msg!(1, "Grid {} countFluid {} countLargerZero {} sum {} avg {} avgLargerZero {} max {}", name, info.count_fluid, info.count_larger_zero, info.sum, info.avg, info.avg_larger_zero, info.max);
    info
}

/// Upstream knSetFlagsFromLevelset kernel (idx).
pub fn kn_set_flags_from_levelset(flags: &mut FlagGrid, phi: &RealGrid, exclude: i32, itype: i32) {
    for idx in 0..flags.len() {
        if phi.data()[idx] < 0.0 && flags.data()[idx] & exclude == 0 {
            flags.data_mut()[idx] = itype;
        }
    }
}
/// Upstream setFlagsFromLevelset.
pub fn set_flags_from_levelset(flags: &mut FlagGrid, phi: &RealGrid, exclude: i32, itype: i32) {
    kn_set_flags_from_levelset(flags, phi, exclude, itype);
}

/// Upstream knSetMACFromLevelset kernel.
pub fn kn_set_mac_from_levelset(v: &mut VecGrid, phi: &RealGrid, c: Vec3) {
    let (sx, sy, sz, is3) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if phi.get_interpolated(Vec3::new(i as Real, j as Real, k as Real)) > 0.0 {
            v.set(i, j, k, c);
        }
    }
}
/// Upstream setMACFromLevelset.
pub fn set_mac_from_levelset(v: &mut VecGrid, phi: &RealGrid, c: Vec3) {
    kn_set_mac_from_levelset(v, phi, c);
}

/// Upstream knFlipComputePotentialTrappedAir kernel (legacy, bnd=1).
#[allow(clippy::too_many_arguments)]
pub fn kn_flip_compute_potential_trapped_air(pot: &mut RealGrid, flags: &FlagGrid, v: &VecGrid, radius: i32, tau_min: Real, tau_max: Real, scale_from_manta: Real, itype: i32, jtype: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    let h = if pot.is_3d() { 1.732 * radius as Real } else { 1.414 * radius as Real };
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if *flags.get(i, j, k) & itype == 0 { continue; }
        let xi = Vec3::new(i as Real, j as Real, k as Real) * scale_from_manta;
        let vi = v.get_centered(i, j, k) * scale_from_manta;
        let mut vdiff = 0.0f32;
        for x in i - radius..=i + radius {
            for y in j - radius..=j + radius {
                for z in k - radius..=k + radius {
                    if (x == i && y == j && z == k) || (*flags.get(x, y, z) & jtype) == 0 { continue; }
                    let xj = Vec3::new(x as Real, y as Real, z as Real) * scale_from_manta;
                    let vj = v.get_centered(x, y, z) * scale_from_manta;
                    let xij = xi - xj;
                    let vij = vi - vj;
                    vdiff += norm(vij) * (1.0 - crate::vectorbase::dot(normalized(vij), normalized(xij))) * (1.0 - norm(xij) / h);
                }
            }
        }
        pot.set(i, j, k, clamp_potential(vdiff, tau_min, tau_max));
    }
}
/// Upstream flipComputePotentialTrappedAir (legacy).
pub fn flip_compute_potential_trapped_air(pot: &mut RealGrid, flags: &FlagGrid, v: &VecGrid, radius: i32, tau_min: Real, tau_max: Real, scale_from_manta: Real, itype: i32, jtype: i32) {
    pot.clear();
    kn_flip_compute_potential_trapped_air(pot, flags, v, radius, tau_min, tau_max, scale_from_manta, itype, jtype);
}

/// Upstream knFlipComputePotentialKineticEnergy kernel (legacy).
pub fn kn_flip_compute_potential_kinetic_energy(pot: &mut RealGrid, flags: &FlagGrid, v: &VecGrid, tau_min: Real, tau_max: Real, scale_from_manta: Real, itype: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if *flags.get(i, j, k) & itype == 0 { continue; }
        let vi = v.get_centered(i, j, k) * scale_from_manta;
        let ek = 0.5 * 125.0 * norm_square(vi);
        pot.set(i, j, k, clamp_potential(ek, tau_min, tau_max));
    }
}
/// Upstream flipComputePotentialKineticEnergy (legacy).
pub fn flip_compute_potential_kinetic_energy(pot: &mut RealGrid, flags: &FlagGrid, v: &VecGrid, tau_min: Real, tau_max: Real, scale_from_manta: Real, itype: i32) {
    pot.clear();
    kn_flip_compute_potential_kinetic_energy(pot, flags, v, tau_min, tau_max, scale_from_manta, itype);
}

/// Upstream knFlipComputePotentialWaveCrest kernel (legacy, bnd=1; raw normal).
#[allow(clippy::too_many_arguments)]
pub fn kn_flip_compute_potential_wave_crest(pot: &mut RealGrid, flags: &FlagGrid, v: &VecGrid, radius: i32, normal: &VecGrid, tau_min: Real, tau_max: Real, scale_from_manta: Real, itype: i32, jtype: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if *flags.get(i, j, k) & itype == 0 { continue; }
        let xi = Vec3::new(i as Real, j as Real, k as Real) * scale_from_manta;
        let vi = v.get_centered(i, j, k) * scale_from_manta;
        let ni = *normal.get(i, j, k);
        let mut kappa = 0.0f32;
        for x in i - radius..=i + radius {
            for y in j - radius..=j + radius {
                for z in k - radius..=k + radius {
                    if (x == i && y == j && z == k) || (*flags.get(x, y, z) & jtype) == 0 { continue; }
                    let xj = Vec3::new(x as Real, y as Real, z as Real) * scale_from_manta;
                    let nj = *normal.get(x, y, z);
                    let xij = xi - xj;
                    if crate::vectorbase::dot(normalized(xij), ni) < 0.0 {
                        let h = if pot.is_3d() { 1.732 * radius as Real } else { 1.414 * radius as Real };
                        kappa += (1.0 - crate::vectorbase::dot(ni, nj)) * (1.0 - norm(xij) / h);
                    }
                }
            }
        }
        if crate::vectorbase::dot(normalized(vi), ni) >= 0.6 {
            pot.set(i, j, k, clamp_potential(kappa, tau_min, tau_max));
        } else {
            pot.set(i, j, k, 0.0);
        }
    }
}
/// Upstream flipComputePotentialWaveCrest (legacy).
pub fn flip_compute_potential_wave_crest(pot: &mut RealGrid, flags: &FlagGrid, v: &VecGrid, radius: i32, normal: &VecGrid, tau_min: Real, tau_max: Real, scale_from_manta: Real, itype: i32, jtype: i32) {
    pot.clear();
    kn_flip_compute_potential_wave_crest(pot, flags, v, radius, normal, tau_min, tau_max, scale_from_manta, itype, jtype);
}

/// Upstream knFlipComputeSurfaceNormals kernel (idx).
pub fn kn_flip_compute_surface_normals(normal: &mut VecGrid, _phi: &RealGrid) {
    for idx in 0..normal.len() {
        let nv = normalized(normal.data()[idx]);
        normal.data_mut()[idx] = nv;
    }
}
/// Upstream flipComputeSurfaceNormals (legacy).
pub fn flip_compute_surface_normals(normal: &mut VecGrid, phi: &RealGrid) {
    gradient_op(normal, phi);
    kn_flip_compute_surface_normals(normal, phi);
}

/// Upstream knFlipUpdateNeighborRatio kernel (legacy, bnd=1).
pub fn kn_flip_update_neighbor_ratio(flags: &FlagGrid, neighbor_ratio: &mut RealGrid, radius: i32, itype: i32, jtype: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if *flags.get(i, j, k) & itype == 0 { continue; }
        let (mut count_fluid, mut count_max_fluid) = (0i32, 0i32);
        for x in i - radius..=i + radius {
            for y in j - radius..=j + radius {
                for z in k - radius..=k + radius {
                    if (x == i && y == j && z == k) || (*flags.get(x, y, z) & jtype) != 0 { continue; }
                    if *flags.get(x, y, z) & itype != 0 {
                        count_fluid += 1;
                        count_max_fluid += 1;
                    } else {
                        count_max_fluid += 1;
                    }
                }
            }
        }
        neighbor_ratio.set(i, j, k, count_fluid as Real / count_max_fluid as Real);
    }
}
/// Upstream flipUpdateNeighborRatio (legacy).
pub fn flip_update_neighbor_ratio(flags: &FlagGrid, neighbor_ratio: &mut RealGrid, radius: i32, itype: i32, jtype: i32) {
    neighbor_ratio.clear();
    kn_flip_update_neighbor_ratio(flags, neighbor_ratio, radius, itype, jtype);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::particle::{PdataReal, PdataVec3, PBUBBLE as PB, PFOAM as PF};
    use crate::vectorbase::Vec3i;

    fn fluid_flags(size: Vec3i) -> FlagGrid {
        let mut f = FlagGrid::flag_new(size, true);
        f.set_const(TYPE_FLUID);
        f
    }

    #[test] fn clamp_and_spline_exact() {
        assert_eq!(clamp_potential(5.0, 1.0, 3.0), 1.0);
        assert_eq!(clamp_potential(0.5, 1.0, 3.0), 0.0);
        assert_eq!(clamp_potential(2.0, 1.0, 3.0), 0.5);
        let c1 = 2.0 / (3.0 * 2.0);
        assert!((cubic_spline(2.0, 0.0, 1) - c1).abs() < 1e-7);
        assert!((cubic_spline(2.0, 2.0, 1) - c1 * 0.25).abs() < 1e-7);
        assert_eq!(cubic_spline(2.0, 4.0, 1), 0.0);
        assert_eq!(cubic_spline(2.0, 5.0, 3), 0.0);
    }

    #[test] fn potentials_uniform_exact() {
        let size = Vec3i::new(9, 9, 9);
        let flags = fluid_flags(size);
        let mut vel = VecGrid::mac_new(size, true);
        vel.set_const(Vec3::new(1.0, 0.0, 0.0));
        let mut phi = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            phi.set(i, j, k, i as Real + 0.5);
        } } }
        let (mut pot_ta, mut pot_wc, mut pot_ke, mut ratio) = (RealGrid::new(size, true), RealGrid::new(size, true), RealGrid::new(size, true), RealGrid::new(size, true));
        let mut normal = VecGrid::new(size, true);
        flip_compute_secondary_particle_potentials(&mut pot_ta, &mut pot_wc, &mut pot_ke, &mut ratio, &flags, &vel, &mut normal, &phi, 1, 0.0, 1.0, 0.0, 1.0, 0.0, 125.0, 1.0, TYPE_FLUID, TYPE_OBSTACLE | TYPE_OUTFLOW | TYPE_INFLOW);
        assert_eq!(pot_ke[(4, 4, 4)], 0.5);
        assert_eq!(pot_ta[(4, 4, 4)], 0.0);
        assert_eq!(pot_wc[(4, 4, 4)], 0.0);
        assert_eq!(ratio[(4, 4, 4)], 1.0);
        assert_eq!(pot_ke[(0, 0, 0)], 0.0);
    }

    #[test] fn sample_single_and_multi_exact() {
        let size = Vec3i::new(5, 5, 5);
        let flags = fluid_flags(size);
        let mut vel = VecGrid::mac_new(size, true);
        vel.set_const(Vec3::new(1.0, 0.0, 0.0));
        let (mut pot_ke, mut pot_ta, mut pot_wc, mut ratio) = (RealGrid::new(size, true), RealGrid::new(size, true), RealGrid::new(size, true), RealGrid::new(size, true));
        pot_ke.set_const(1.0);
        pot_ta.set_const(1.0);
        let mut pts = BasicParticleSystem::basic_new();
        let mut v_sec = PdataVec3::from_data(vec![]);
        let mut l_sec = PdataReal::from_data(vec![]);
        flip_sample_secondary_particles("single", &flags, &vel, &mut pts, &mut v_sec, &mut l_sec, 0.0, 3.0, &pot_ta, &pot_wc, &pot_ke, &ratio, 0.5, 0.9, 1.0, 1.0, 1.0, TYPE_FLUID).unwrap();
        assert_eq!(pts.size(), 125);
        assert_eq!(v_sec.data.len(), 125);
        assert_eq!(l_sec.data.len(), 125);
        for i in 0..125 {
            assert_eq!(pts.data[i as usize].flag_part(), PSPRAY);
            assert!(l_sec.data[i as usize] >= 2.0 && l_sec.data[i as usize] <= 2.1, "{}", l_sec.data[i as usize]);
            assert!(v_sec.data[i as usize].is_valid());
        }
        assert!(flip_sample_secondary_particles("bogus", &flags, &vel, &mut pts, &mut v_sec, &mut l_sec, 0.0, 3.0, &pot_ta, &pot_wc, &pot_ke, &ratio, 0.5, 0.9, 1.0, 1.0, 1.0, TYPE_FLUID).is_err());
        // multiple: 8 sub-cylinders per cell, bubble ratio
        let size3 = Vec3i::new(3, 3, 3);
        let flags3 = fluid_flags(size3);
        let vel3 = VecGrid::mac_new(size3, true);
        let (mut ke3, mut ta3, mut wc3, mut ratio3) = (RealGrid::new(size3, true), RealGrid::new(size3, true), RealGrid::new(size3, true), RealGrid::new(size3, true));
        ke3.set_const(1.0);
        ta3.set_const(1.0);
        ratio3.set_const(1.0);
        let mut pts3 = BasicParticleSystem::basic_new();
        let mut v3 = PdataVec3::from_data(vec![]);
        let mut l3 = PdataReal::from_data(vec![]);
        flip_sample_secondary_particles("multiple", &flags3, &vel3, &mut pts3, &mut v3, &mut l3, 0.0, 3.0, &ta3, &wc3, &ke3, &ratio3, 0.5, 0.9, 1.0, 1.0, 1.0, TYPE_FLUID).unwrap();
        assert_eq!(pts3.size(), 27 * 8);
        assert!(pts3.data.iter().all(|p| p.flag_part() == PB));
    }

    fn update_setup(ratio_v: Real, vel_c: Vec3, pos: Vec3) -> (Vec3i, FlagGrid, VecGrid, RealGrid, BasicParticleSystem, PdataVec3, PdataReal, PdataVec3) {
        let size = Vec3i::new(9, 9, 9);
        let flags = fluid_flags(size);
        let mut vel = VecGrid::mac_new(size, true);
        vel.set_const(vel_c);
        let mut ratio = RealGrid::new(size, true);
        ratio.set_const(ratio_v);
        let mut pts = BasicParticleSystem::basic_new();
        pts.add_particle(pos);
        let v_sec = PdataVec3::from_data(vec![Vec3::ZERO]);
        let l_sec = PdataReal::from_data(vec![10.0]);
        let f_sec = PdataVec3::from_data(vec![Vec3::ZERO]);
        (size, flags, vel, ratio, pts, v_sec, l_sec, f_sec)
    }

    #[test] fn update_linear_branches_exact() {
        let grav = Vec3::new(0.0, -10.0, 0.0);
        // spray
        let (_s, flags, vel, ratio, mut pts, mut v_sec, mut l_sec, f_sec) = update_setup(0.0, Vec3::ZERO, Vec3::new(4.5, 4.5, 4.5));
        flip_update_secondary_particles("linear", &mut pts, &mut v_sec, &mut l_sec, &f_sec, &flags, &vel, &ratio, 1, grav, 1.0, 1.0, 0.5, 0.9, 0.1, false, 1.0, PTRACER, 0, TYPE_FLUID).unwrap();
        assert_eq!(pts.size(), 1);
        assert_eq!(pts.data[0].flag_part(), PSPRAY);
        assert!(norm(v_sec.data[0] - Vec3::new(0.0, -1.0, 0.0)) < 1e-6, "{:?}", v_sec.data[0]);
        assert!(norm(pts.get_pos(0) - Vec3::new(4.5, 4.4, 4.5)) < 1e-6, "{:?}", pts.get_pos(0));
        assert!((l_sec.data[0] - 9.9).abs() < 1e-6);
        // bubble
        let (_s, flags, vel, ratio, mut pts, mut v_sec, mut l_sec, f_sec) = update_setup(1.0, Vec3::new(2.0, 0.0, 0.0), Vec3::new(4.5, 4.5, 4.5));
        flip_update_secondary_particles("linear", &mut pts, &mut v_sec, &mut l_sec, &f_sec, &flags, &vel, &ratio, 1, grav, 1.0, 1.0, 0.5, 0.9, 0.1, false, 1.0, PTRACER, 0, TYPE_FLUID).unwrap();
        assert_eq!(pts.data[0].flag_part(), PB);
        assert!(norm(v_sec.data[0] - Vec3::new(2.0, 1.0, 0.0)) < 1e-5, "{:?}", v_sec.data[0]);
        assert!(norm(pts.get_pos(0) - Vec3::new(4.7, 4.6, 4.5)) < 1e-5, "{:?}", pts.get_pos(0));
        // foam
        let (_s, flags, vel, ratio, mut pts, mut v_sec, mut l_sec, f_sec) = update_setup(0.7, Vec3::new(2.0, 0.0, 0.0), Vec3::new(4.5, 4.5, 4.5));
        flip_update_secondary_particles("linear", &mut pts, &mut v_sec, &mut l_sec, &f_sec, &flags, &vel, &ratio, 1, grav, 1.0, 1.0, 0.5, 0.9, 0.1, false, 1.0, PTRACER, 0, TYPE_FLUID).unwrap();
        assert_eq!(pts.data[0].flag_part(), PF);
        assert_eq!(v_sec.data[0], Vec3::ZERO);
        assert!(norm(pts.get_pos(0) - Vec3::new(4.7, 4.5, 4.5)) < 1e-6, "{:?}", pts.get_pos(0));
        // lifetime expiry and out-of-bounds kill
        let (_s, flags, vel, ratio, mut pts, mut v_sec, mut l_sec, f_sec) = update_setup(0.0, Vec3::ZERO, Vec3::new(4.5, 4.5, 4.5));
        l_sec.data[0] = 0.05;
        flip_update_secondary_particles("linear", &mut pts, &mut v_sec, &mut l_sec, &f_sec, &flags, &vel, &ratio, 1, grav, 1.0, 1.0, 0.5, 0.9, 0.1, false, 1.0, PTRACER, 0, TYPE_FLUID).unwrap();
        assert_eq!(pts.size(), 0);
        let (_s, flags, vel, ratio, mut pts, mut v_sec, mut l_sec, f_sec) = update_setup(0.7, Vec3::new(2.0, 0.0, 0.0), Vec3::new(100.0, 4.5, 4.5));
        flip_update_secondary_particles("linear", &mut pts, &mut v_sec, &mut l_sec, &f_sec, &flags, &vel, &ratio, 1, grav, 1.0, 1.0, 0.5, 0.9, 0.1, false, 1.0, PTRACER, 0, TYPE_FLUID).unwrap();
        assert_eq!(pts.size(), 0);
    }

    #[test] fn update_cubic_constant_exact() {
        let grav = Vec3::new(0.0, -10.0, 0.0);
        let (_s, flags, vel, ratio, mut pts, mut v_sec, mut l_sec, f_sec) = update_setup(0.7, Vec3::new(2.0, 0.0, 0.0), Vec3::new(4.5, 4.5, 4.5));
        flip_update_secondary_particles("cubic", &mut pts, &mut v_sec, &mut l_sec, &f_sec, &flags, &vel, &ratio, 1, grav, 1.0, 1.0, 0.5, 0.9, 0.1, false, 1.0, PTRACER, 0, TYPE_FLUID).unwrap();
        assert_eq!(pts.data[0].flag_part(), PF);
        assert!(norm(pts.get_pos(0) - Vec3::new(4.7, 4.5, 4.5)) < 1e-5, "{:?}", pts.get_pos(0));
        let (_s, flags, vel, ratio, mut pts, mut v_sec, mut l_sec, f_sec) = update_setup(1.0, Vec3::new(2.0, 0.0, 0.0), Vec3::new(4.5, 4.5, 4.5));
        flip_update_secondary_particles("cubic", &mut pts, &mut v_sec, &mut l_sec, &f_sec, &flags, &vel, &ratio, 1, grav, 1.0, 1.0, 0.5, 0.9, 0.1, false, 1.0, PTRACER, 0, TYPE_FLUID).unwrap();
        assert_eq!(pts.data[0].flag_part(), PB);
        assert!(norm(v_sec.data[0] - Vec3::new(2.0, 1.0, 0.0)) < 1e-5, "{:?}", v_sec.data[0]);
    }

    #[test] fn delete_and_levelset_helpers_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = fluid_flags(size);
        flags.set(4, 4, 4, TYPE_OUTFLOW);
        let mut pts = BasicParticleSystem::basic_new();
        pts.add_particle(Vec3::new(4.5, 4.5, 4.5));
        pts.add_particle(Vec3::new(3.5, 4.5, 4.5));
        pts.add_particle(Vec3::new(20.5, 4.5, 4.5));
        flip_delete_particles_in_obstacle(&mut pts, &flags);
        assert_eq!(pts.size(), 1);
        assert_eq!(pts.get_pos(0), Vec3::new(3.5, 4.5, 4.5));
        // setFlagsFromLevelset
        let mut flags2 = FlagGrid::flag_new(size, true);
        flags2.set_const(TYPE_EMPTY);
        flags2.set(4, 4, 4, TYPE_OBSTACLE);
        let mut phi = RealGrid::new(size, true);
        phi.set_const(-1.0);
        set_flags_from_levelset(&mut flags2, &phi, TYPE_OBSTACLE, TYPE_FLUID);
        assert_eq!(flags2[(3, 4, 4)], TYPE_FLUID);
        assert_eq!(flags2[(4, 4, 4)], TYPE_OBSTACLE);
        // setMACFromLevelset
        let mut phi2 = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            phi2.set(i, j, k, i as Real + 0.5 - 4.5);
        } } }
        let mut vel = VecGrid::mac_new(size, true);
        set_mac_from_levelset(&mut vel, &phi2, Vec3::new(3.0, 0.0, 0.0));
        assert_eq!(vel[(5, 4, 4)], Vec3::new(3.0, 0.0, 0.0));
        assert_eq!(vel[(4, 4, 4)], Vec3::ZERO);
        // legacy neighbor ratio: 24 fluid of 25 counted (1 obstacle excluded)
        let mut flags3 = fluid_flags(size);
        flags3.set(3, 4, 4, TYPE_EMPTY);
        flags3.set(5, 4, 4, TYPE_OBSTACLE);
        let mut ratio = RealGrid::new(size, true);
        flip_update_neighbor_ratio(&flags3, &mut ratio, 1, TYPE_FLUID, TYPE_OBSTACLE);
        assert!((ratio[(4, 4, 4)] - 0.96).abs() < 1e-6, "{}", ratio[(4, 4, 4)]);
        // legacy kinetic energy (kernel has no bnd upstream: restrict to interior fluid cells)
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            if i == 0 || j == 0 || k == 0 || i == 8 || j == 8 || k == 8 { flags3.set(i, j, k, TYPE_EMPTY); }
        } } }
        let mut velc = VecGrid::mac_new(size, true);
        velc.set_const(Vec3::new(1.0, 0.0, 0.0));
        let mut pot = RealGrid::new(size, true);
        flip_compute_potential_kinetic_energy(&mut pot, &flags3, &velc, 0.0, 125.0, 1.0, TYPE_FLUID);
        assert_eq!(pot[(4, 4, 4)], 0.5);
        // debug grid info on const 2.0 over interior fluid cells (7^3=343)
        let mut grid = RealGrid::new(size, true);
        grid.set_const(2.0);
        let info = debug_grid_info(&flags, &grid, "test", TYPE_FLUID);
        assert_eq!(info.count_fluid, 343 - 1);
        assert_eq!(info.count_larger_zero, 342);
        assert_eq!(info.sum, 684.0);
        assert_eq!(info.max, 2.0);
        assert!((info.avg - 2.0).abs() < 1e-6);
    }
}
