//! Port of upstream source/plugin/extforces.cpp.
//! dt/dx are explicit parameters where upstream reads them from the
//! FluidSolver parent. GPL upstream file (see header there).

use crate::commonkernels::{curl_op, get_centered_kernel, grid_norm_kernel};
use crate::general::Error;
use crate::grid::{cell_type::*, FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::particle::{BasicParticleSystem, ParticleIndexSystem};
use crate::vectorbase::{cross, dot, normalize, not_zero, Real, Vec3, Vec3i};

/// Upstream KnApplyForceField kernel (bnd=1).
pub fn kn_apply_force_field(flags: &FlagGrid, vel: &mut VecGrid, force: &VecGrid, include: Option<&RealGrid>, additive: bool, is_mac: bool) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let (cur_fluid, cur_empty) = (flags.is_fluid(i, j, k), flags.is_empty_cell(i, j, k));
        if !cur_fluid && !cur_empty { continue; }
        if let Some(inc) = include { if *inc.get(i, j, k) > 0.0 { continue; } }
        let force_x = if is_mac { force.get(i, j, k).x } else { 0.5 * (force.get(i - 1, j, k).x + force.get(i, j, k).x) };
        let force_y = if is_mac { force.get(i, j, k).y } else { 0.5 * (force.get(i, j - 1, k).y + force.get(i, j, k).y) };
        let mut force_z = 0.0f32;
        if vel.is_3d() { force_z = if is_mac { force.get(i, j, k).z } else { 0.5 * (force.get(i, j, k - 1).z + force.get(i, j, k).z) }; }
        if flags.is_fluid(i - 1, j, k) || (cur_fluid && flags.is_empty_cell(i - 1, j, k)) {
            let c = vel.get_mut(i, j, k);
            c.x = if additive { c.x + force_x } else { force_x };
        }
        if flags.is_fluid(i, j - 1, k) || (cur_fluid && flags.is_empty_cell(i, j - 1, k)) {
            let c = vel.get_mut(i, j, k);
            c.y = if additive { c.y + force_y } else { force_y };
        }
        if vel.is_3d() && (flags.is_fluid(i, j, k - 1) || (cur_fluid && flags.is_empty_cell(i, j, k - 1))) {
            let c = vel.get_mut(i, j, k);
            c.z = if additive { c.z + force_z } else { force_z };
        }
    }
}

/// Upstream KnApplyForce kernel (bnd=1).
pub fn kn_apply_force(flags: &FlagGrid, vel: &mut VecGrid, force: Vec3, exclude: Option<&RealGrid>, additive: bool) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let (cur_fluid, cur_empty) = (flags.is_fluid(i, j, k), flags.is_empty_cell(i, j, k));
        if !cur_fluid && !cur_empty { continue; }
        if let Some(ex) = exclude { if *ex.get(i, j, k) < 0.0 { continue; } }
        if flags.is_fluid(i - 1, j, k) || (cur_fluid && flags.is_empty_cell(i - 1, j, k)) {
            let c = vel.get_mut(i, j, k);
            c.x = if additive { c.x + force.x } else { force.x };
        }
        if flags.is_fluid(i, j - 1, k) || (cur_fluid && flags.is_empty_cell(i, j - 1, k)) {
            let c = vel.get_mut(i, j, k);
            c.y = if additive { c.y + force.y } else { force.y };
        }
        if vel.is_3d() && (flags.is_fluid(i, j, k - 1) || (cur_fluid && flags.is_empty_cell(i, j, k - 1))) {
            let c = vel.get_mut(i, j, k);
            c.z = if additive { c.z + force.z } else { force.z };
        }
    }
}

/// Upstream addGravity(flags, vel, gravity, exclude, scale, dt).
pub fn add_gravity(flags: &FlagGrid, vel: &mut VecGrid, gravity: Vec3, exclude: Option<&RealGrid>, scale: bool, dt: Real) {
    let grid_scale = if scale { flags.get_dx() } else { 1.0 };
    let f = gravity * dt / grid_scale;
    kn_apply_force(flags, vel, f, exclude, true);
}
/// Upstream addGravityNoScale (deprecated equivalent, scale=false).
pub fn add_gravity_no_scale(flags: &FlagGrid, vel: &mut VecGrid, gravity: Vec3, exclude: Option<&RealGrid>, dt: Real) {
    add_gravity(flags, vel, gravity, exclude, false, dt);
}

/// Upstream KnAddBuoyancy kernel (bnd=1).
pub fn kn_add_buoyancy(flags: &FlagGrid, factor: &RealGrid, vel: &mut VecGrid, strength: Vec3) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if !flags.is_fluid(i, j, k) { continue; }
        let cell = vel.get_mut(i, j, k);
        if flags.is_fluid(i - 1, j, k) { cell.x += (0.5 * strength.x) * (factor.get(i, j, k) + factor.get(i - 1, j, k)); }
        if flags.is_fluid(i, j - 1, k) { cell.y += (0.5 * strength.y) * (factor.get(i, j, k) + factor.get(i, j - 1, k)); }
        if is3 && flags.is_fluid(i, j, k - 1) { cell.z += (0.5 * strength.z) * (factor.get(i, j, k) + factor.get(i, j, k - 1)); }
    }
}

/// Upstream addBuoyancy(flags, density, vel, gravity, coefficient, scale, dt).
pub fn add_buoyancy(flags: &FlagGrid, density: &RealGrid, vel: &mut VecGrid, gravity: Vec3, coefficient: Real, scale: bool, dt: Real) {
    let grid_scale = if scale { flags.get_dx() } else { 1.0 };
    let f = -gravity * dt / grid_scale * coefficient;
    kn_add_buoyancy(flags, density, vel, f);
}

/// Upstream convertDescToVec helper.
pub fn convert_desc_to_vec(desc: &str) -> Result<([bool; 3], [bool; 3]), Error> {
    let (mut lo, mut up) = ([false; 3], [false; 3]);
    for c in desc.chars() {
        match c {
            'x' => lo[0] = true,
            'y' => lo[1] = true,
            'z' => lo[2] = true,
            'X' => up[0] = true,
            'Y' => up[1] = true,
            'Z' => up[2] = true,
            _ => return Err(Error::new("invalid character in boundary description string. Only [xyzXYZ] allowed.")),
        }
    }
    Ok((lo, up))
}

/// Upstream setOpenBound(flags, bWidth, openBound, type).
pub fn set_open_bound(flags: &mut FlagGrid, b_width: i32, open_bound: &str, ty: i32) -> Result<(), Error> {
    if open_bound.is_empty() { return Ok(()); }
    let (lo, up) = convert_desc_to_vec(open_bound)?;
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let lo_x = lo[0] && i <= b_width;
        let lo_y = lo[1] && j <= b_width;
        let up_x = up[0] && i >= sx - b_width - 1;
        let up_y = up[1] && j >= sy - b_width - 1;
        let inner_i = i > b_width && i < sx - b_width - 1;
        let inner_j = j > b_width && j < sy - b_width - 1;
        if !is3 && (lo_x || up_x || lo_y || up_y) {
            if (lo_x || up_x || inner_i) && (lo_y || up_y || inner_j) && flags.is_obstacle(i, j, k) {
                *flags.get_mut(i, j, k) = ty;
            }
        } else {
            let lo_z = lo[2] && k <= b_width;
            let up_z = up[2] && k >= sz - b_width - 1;
            let inner_k = k > b_width && k < sz - b_width - 1;
            if lo_x || up_x || lo_y || up_y || lo_z || up_z {
                if (lo_x || up_x || inner_i) && (lo_y || up_y || inner_j) && (lo_z || up_z || inner_k) && flags.is_obstacle(i, j, k) {
                    *flags.get_mut(i, j, k) = ty;
                }
            }
        }
    }
    Ok(())
}

/// Upstream resetOutflow(flags, phi, parts, real, index, indexSys).
pub fn reset_outflow(flags: &mut FlagGrid, phi: Option<&mut RealGrid>, parts: Option<&mut BasicParticleSystem>, real: Option<&mut RealGrid>, index: Option<&Grid<i32>>, index_sys: Option<&ParticleIndexSystem>) {
    let mut parts = parts;
    if let Some(p) = parts.as_deref_mut() {
        if index.is_none() || index_sys.is_none() {
            if phi.is_some() {
                let _ = (); // upstream debMsg level 1 (enhanced access hint)
                crate::deb_msg!(1, "resetOpenBound for phi and particles, but missing index and indexSys for enhanced particle access!");
            }
            for idx in 0..p.size() {
                if p.is_active(idx) && flags.is_in_bounds_vec3(p.get_pos(idx), 0) && flags.is_outflow_at(p.get_pos(idx)) {
                    let _ = p.kill(idx);
                }
            }
        }
    }
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    let mut phi = phi;
    let mut real = real;
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_outflow(i, j, k) { continue; }
        let v = (*flags.get(i, j, k) | TYPE_EMPTY) & !TYPE_FLUID;
        *flags.get_mut(i, j, k) = v;
        if let (Some(p), Some(index_g), Some(isys)) = (parts.as_deref_mut(), index, index_sys) {
            let isys_idx = flags.base().index(i, j, k);
            let p_start = index_g.data()[isys_idx as usize] as i64;
            let p_end = if flags.is_in_bounds_idx(isys_idx + 1) { index_g.data()[(isys_idx + 1) as usize] as i64 } else { isys.size() };
            for pp in p_start..p_end {
                let psrc = isys.data[pp as usize].source_index;
                if psrc >= 0 && p.is_active(psrc) && flags.is_in_bounds_vec3(p.get_pos(psrc), 0) {
                    let _ = p.kill(psrc);
                }
            }
        }
        if let Some(phi_g) = phi.as_deref_mut() { phi_g.set(i, j, k, 0.5); }
        if let Some(real_g) = real.as_deref_mut() { real_g.set(i, j, k, 0.0); }
    }
    if let Some(p) = parts.as_deref_mut() { p.do_compress(); }
}

/// Upstream KnSetInflow kernel.
pub fn kn_set_inflow(vel: &mut VecGrid, dim: usize, p0: i32, val: Vec3) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let p = [i, j, k];
        if p[dim] == p0 || p[dim] == p0 + 1 {
            vel.set(i, j, k, val);
        }
    }
}

/// Upstream setInflowBcs(vel, dir, value).
pub fn set_inflow_bcs(vel: &mut VecGrid, dir: &str, value: Vec3) -> Result<(), Error> {
    for c in dir.chars() {
        if ('x'..='z').contains(&c) {
            kn_set_inflow(vel, (c as u32 - 'x' as u32) as usize, 0, value);
        } else if ('X'..='Z').contains(&c) {
            let dim = (c as u32 - 'X' as u32) as usize;
            kn_set_inflow(vel, dim, vel.get_size()[dim] - 1, value);
        } else {
            return Err(Error::new("invalid character in direction string. Only [xyzXYZ] allowed."));
        }
    }
    Ok(())
}

/// Upstream KnSetWallBcs kernel.
pub fn kn_set_wall_bcs(flags: &FlagGrid, vel: &mut VecGrid, obvel: Option<&VecGrid>) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let cur_fluid = flags.is_fluid(i, j, k);
        let cur_obs = flags.is_obstacle(i, j, k);
        if !cur_fluid && !cur_obs { continue; }
        let mut bcs_vel = Vec3::ZERO;
        if let Some(ob) = obvel {
            bcs_vel = *ob.get(i, j, k);
            if !ob.is_3d() { bcs_vel.z = 0.0; }
        }
        let cell = vel.get_mut(i, j, k);
        if i > 0 && flags.is_obstacle(i - 1, j, k) { cell.x = bcs_vel.x; }
        if i > 0 && cur_obs && flags.is_fluid(i - 1, j, k) { cell.x = bcs_vel.x; }
        if j > 0 && flags.is_obstacle(i, j - 1, k) { cell.y = bcs_vel.y; }
        if j > 0 && cur_obs && flags.is_fluid(i, j - 1, k) { cell.y = bcs_vel.y; }
        if !is3 {
            cell.z = 0.0;
        } else {
            if k > 0 && flags.is_obstacle(i, j, k - 1) { cell.z = bcs_vel.z; }
            if k > 0 && cur_obs && flags.is_fluid(i, j, k - 1) { cell.z = bcs_vel.z; }
        }
        if cur_fluid {
            if (i > 0 && flags.is_stick(i - 1, j, k)) || (i < sx - 1 && flags.is_stick(i + 1, j, k)) {
                cell.y = 0.0; cell.z = 0.0;
            }
            if (j > 0 && flags.is_stick(i, j - 1, k)) || (j < sy - 1 && flags.is_stick(i, j + 1, k)) {
                cell.x = 0.0; cell.z = 0.0;
            }
            if is3 && ((k > 0 && flags.is_stick(i, j, k - 1)) || (k < sz - 1 && flags.is_stick(i, j, k + 1))) {
                cell.x = 0.0; cell.y = 0.0;
            }
        }
    }
}

/// Upstream KnSetWallBcsFrac kernel (obvel unused upstream in body).
pub fn kn_set_wall_bcs_frac(flags: &FlagGrid, vel: &VecGrid, vel_target: &mut VecGrid, obvel: Option<&VecGrid>, phi_obs: &RealGrid, _boundary_width: i32) {
    let _ = obvel;
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let cur_fluid = flags.is_fluid(i, j, k);
        let cur_obs = flags.is_obstacle(i, j, k);
        vel_target.set(i, j, k, *vel.get(i, j, k));
        if !cur_fluid && !cur_obs { continue; }
        if !flags.is_in_bounds_bnd(Vec3i::new(i, j, k), 1) { continue; }
        let g = |ii: i32, jj: i32, kk: i32| *phi_obs.get(ii, jj, kk);
        if cur_obs || flags.is_obstacle(i - 1, j, k) {
            let tmp1 = 0.5 * (g(i, j, k) + g(i - 1, j, k));
            let phi1 = 0.5 * (tmp1 + 0.5 * (g(i, j + 1, k) + g(i - 1, j + 1, k)));
            let phi2 = 0.5 * (tmp1 + 0.5 * (g(i, j - 1, k) + g(i - 1, j - 1, k)));
            let mut dphi = Vec3::new(g(i, j, k) - g(i - 1, j, k), phi1 - phi2, 0.0);
            if phi_obs.is_3d() {
                let phi1z = 0.5 * (tmp1 + 0.5 * (g(i, j, k + 1) + g(i - 1, j, k + 1)));
                let phi2z = 0.5 * (tmp1 + 0.5 * (g(i, j, k - 1) + g(i - 1, j, k - 1)));
                dphi.z = phi1z - phi2z;
            }
            normalize(&mut dphi);
            let vel_mac = vel.get_at_mac_x(i, j, k);
            vel_target.get_mut(i, j, k).x = vel_mac.x - dot(dphi, vel_mac) * dphi.x;
        }
        if cur_obs || flags.is_obstacle(i, j - 1, k) {
            let tmp1 = 0.5 * (g(i, j, k) + g(i, j - 1, k));
            let phi1 = 0.5 * (tmp1 + 0.5 * (g(i + 1, j, k) + g(i + 1, j - 1, k)));
            let phi2 = 0.5 * (tmp1 + 0.5 * (g(i - 1, j, k) + g(i - 1, j - 1, k)));
            let mut dphi = Vec3::new(phi1 - phi2, g(i, j, k) - g(i, j - 1, k), 0.0);
            if phi_obs.is_3d() {
                let phi1z = 0.5 * (tmp1 + 0.5 * (g(i, j, k + 1) + g(i, j - 1, k + 1)));
                let phi2z = 0.5 * (tmp1 + 0.5 * (g(i, j, k - 1) + g(i, j - 1, k - 1)));
                dphi.z = phi1z - phi2z;
            }
            normalize(&mut dphi);
            let vel_mac = vel.get_at_mac_y(i, j, k);
            vel_target.get_mut(i, j, k).y = vel_mac.y - dot(dphi, vel_mac) * dphi.y;
        }
        if phi_obs.is_3d() && (cur_obs || flags.is_obstacle(i, j, k - 1)) {
            let tmp1 = 0.5 * (g(i, j, k) + g(i, j, k - 1));
            let phi1x = 0.5 * (tmp1 + 0.5 * (g(i + 1, j, k) + g(i + 1, j, k - 1)));
            let phi2x = 0.5 * (tmp1 + 0.5 * (g(i - 1, j, k) + g(i - 1, j, k - 1)));
            let phi1y = 0.5 * (tmp1 + 0.5 * (g(i, j + 1, k) + g(i, j + 1, k - 1)));
            let phi2y = 0.5 * (tmp1 + 0.5 * (g(i, j - 1, k) + g(i, j - 1, k - 1)));
            let mut dphi = Vec3::new(phi1x - phi2x, phi1y - phi2y, g(i, j, k) - g(i, j, k - 1));
            normalize(&mut dphi);
            let vel_mac = vel.get_at_mac_z(i, j, k);
            vel_target.get_mut(i, j, k).z = vel_mac.z - dot(dphi, vel_mac) * dphi.z;
        }
    }
}

/// Upstream setWallBcs(flags, vel, obvel, fractions, phiObs, boundaryWidth).
pub fn set_wall_bcs(flags: &FlagGrid, vel: &mut VecGrid, obvel: Option<&VecGrid>, fractions: Option<&VecGrid>, phi_obs: Option<&RealGrid>, boundary_width: i32) {
    if phi_obs.is_none() || fractions.is_none() {
        kn_set_wall_bcs(flags, vel, obvel);
    } else {
        let mut tmp = VecGrid::mac_new(vel.get_size(), vel.is_3d());
        kn_set_wall_bcs_frac(flags, vel, &mut tmp, obvel, phi_obs.unwrap(), boundary_width);
        vel.swap(&mut tmp).unwrap();
    }
}

/// Upstream KnAddForceIfLower kernel (bnd=1).
pub fn kn_add_force_if_lower(flags: &FlagGrid, vel: &mut VecGrid, force: &VecGrid) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let (cur_fluid, cur_empty) = (flags.is_fluid(i, j, k), flags.is_empty_cell(i, j, k));
        if !cur_fluid && !cur_empty { continue; }
        let cell = vel.get_mut(i, j, k);
        if flags.is_fluid(i - 1, j, k) || (cur_fluid && flags.is_empty_cell(i - 1, j, k)) {
            let fm = 0.5 * (force.get(i - 1, j, k).x + force.get(i, j, k).x);
            let (mn, mx, sum) = (cell.x.min(fm), cell.x.max(fm), cell.x + fm);
            cell.x = if fm > 0.0 { sum.min(mx) } else { sum.max(mn) };
        }
        if flags.is_fluid(i, j - 1, k) || (cur_fluid && flags.is_empty_cell(i, j - 1, k)) {
            let fm = 0.5 * (force.get(i, j - 1, k).y + force.get(i, j, k).y);
            let (mn, mx, sum) = (cell.y.min(fm), cell.y.max(fm), cell.y + fm);
            cell.y = if fm > 0.0 { sum.min(mx) } else { sum.max(mn) };
        }
        if is3 && (flags.is_fluid(i, j, k - 1) || (cur_fluid && flags.is_empty_cell(i, j, k - 1))) {
            let fm = 0.5 * (force.get(i, j, k - 1).z + force.get(i, j, k).z);
            let (mn, mx, sum) = (cell.z.min(fm), cell.z.max(fm), cell.z + fm);
            cell.z = if fm > 0.0 { sum.min(mx) } else { sum.max(mn) };
        }
    }
}

/// Upstream setInitialVelocity = KnAddForceIfLower.
pub fn set_initial_velocity(flags: &FlagGrid, vel: &mut VecGrid, invel: &VecGrid) {
    kn_add_force_if_lower(flags, vel, invel);
}

/// Upstream KnConfForce kernel (bnd=1).
pub fn kn_conf_force(force: &mut VecGrid, grid: &RealGrid, curl: &VecGrid, str_in: Real, str_grid: Option<&RealGrid>) {
    let (sx, sy, sz, is3) = (grid.get_size_x(), grid.get_size_y(), grid.get_size_z(), grid.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let mut grad = 0.5 * Vec3::new(grid.get(i + 1, j, k) - grid.get(i - 1, j, k), grid.get(i, j + 1, k) - grid.get(i, j - 1, k), 0.0);
        if is3 { grad.z = 0.5 * (grid.get(i, j, k + 1) - grid.get(i, j, k - 1)); }
        normalize(&mut grad);
        let s = str_in + str_grid.map(|g| *g.get(i, j, k)).unwrap_or(0.0);
        force.set(i, j, k, s * cross(grad, *curl.get(i, j, k)));
    }
}

/// Upstream vorticityConfinement(vel, flags, strength, strengthCell).
pub fn vorticity_confinement(vel: &mut VecGrid, flags: &FlagGrid, strength: Real, strength_cell: Option<&RealGrid>) {
    let size = vel.get_size();
    let mut vel_center = VecGrid::new(size, vel.is_3d());
    let mut curl = VecGrid::new(size, vel.is_3d());
    let mut force = VecGrid::new(size, vel.is_3d());
    let mut norm_g = RealGrid::new(size, vel.is_3d());
    get_centered_kernel(&mut vel_center, vel);
    curl_op(&vel_center, &mut curl);
    grid_norm_kernel(&mut norm_g, &curl);
    kn_conf_force(&mut force, &norm_g, &curl, strength, strength_cell);
    kn_apply_force_field(flags, vel, &force, None, true, false);
}

/// Upstream addForceField / setForceField.
pub fn add_force_field(flags: &FlagGrid, vel: &mut VecGrid, force: &VecGrid, region: Option<&RealGrid>, is_mac: bool) {
    kn_apply_force_field(flags, vel, force, region, true, is_mac);
}
pub fn set_force_field(flags: &FlagGrid, vel: &mut VecGrid, force: &VecGrid, region: Option<&RealGrid>, is_mac: bool) {
    kn_apply_force_field(flags, vel, force, region, false, is_mac);
}

/// Upstream KnDissolveSmoke kernel.
#[allow(clippy::too_many_arguments)]
pub fn kn_dissolve_smoke(flags: &FlagGrid, density: &mut RealGrid, heat: Option<&mut RealGrid>, red: Option<&mut RealGrid>, green: Option<&mut RealGrid>, blue: Option<&mut RealGrid>, log_falloff: bool, dydx: Real, fac: Real) {
    let (sx, sy, sz, is3) = (density.get_size_x(), density.get_size_y(), density.get_size_z(), density.is_3d());
    let (mut heat, mut red, mut green, mut blue) = (heat, red, green, blue);
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_fluid(i, j, k) { continue; }
        if log_falloff {
            density.set(i, j, k, density.get(i, j, k) * fac);
            if let Some(h) = heat.as_deref_mut() { h.set(i, j, k, h.get(i, j, k) * fac); }
            if red.is_some() {
                if let Some(r) = red.as_deref_mut() { r.set(i, j, k, r.get(i, j, k) * fac); }
                if let Some(g) = green.as_deref_mut() { g.set(i, j, k, g.get(i, j, k) * fac); }
                if let Some(b) = blue.as_deref_mut() { b.set(i, j, k, b.get(i, j, k) * fac); }
            }
        } else {
            let d = *density.get(i, j, k);
            let nd = (d - dydx).max(0.0);
            density.set(i, j, k, nd);
            if let Some(h) = heat.as_deref_mut() {
                let hv = *h.get(i, j, k);
                let nhv = if hv.abs() < dydx { 0.0 } else if hv > 0.0 { hv - dydx } else { hv + dydx };
                h.set(i, j, k, nhv);
            }
            if red.is_some() && not_zero(d) {
                let f = nd / d;
                if let Some(r) = red.as_deref_mut() { r.set(i, j, k, r.get(i, j, k) * f); }
                if let Some(g) = green.as_deref_mut() { g.set(i, j, k, g.get(i, j, k) * f); }
                if let Some(b) = blue.as_deref_mut() { b.set(i, j, k, b.get(i, j, k) * f); }
            }
        }
    }
}

/// Upstream dissolveSmoke(flags, density, heat, red, green, blue, speed=5, logFalloff=true).
#[allow(clippy::too_many_arguments)]
pub fn dissolve_smoke(flags: &FlagGrid, density: &mut RealGrid, heat: Option<&mut RealGrid>, red: Option<&mut RealGrid>, green: Option<&mut RealGrid>, blue: Option<&mut RealGrid>, speed: i32, log_falloff: bool) {
    let dydx = 1.0 / speed.max(1) as Real;
    let fac = 1.0 - dydx;
    kn_dissolve_smoke(flags, density, heat, red, green, blue, log_falloff, dydx, fac);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fluid_flags(n: i32) -> FlagGrid {
        let size = Vec3i::new(n, n, n);
        let mut f = FlagGrid::flag_new(size, true);
        f.init_domain(1, "xXyYzZ", "", "", "", None);
        f.fill_grid(TYPE_FLUID);
        f
    }
    #[test] fn gravity_and_buoyancy() {
        let flags = fluid_flags(9);
        let size = flags.get_size();
        let mut vel = VecGrid::mac_new(size, true);
        add_gravity(&flags, &mut vel, Vec3::new(0.0, -9.8, 0.0), None, true, 0.1);
        let expect = -9.8 * 0.1 / (1.0 / 9.0);
        assert!((vel[(4, 4, 4)].y - expect).abs() < 1e-4, "{} vs {expect}", vel[(4, 4, 4)].y);
        let mut vel2 = VecGrid::mac_new(size, true);
        let mut dens = RealGrid::new(size, true);
        dens.set_const(2.0);
        add_buoyancy(&flags, &dens, &mut vel2, Vec3::new(0.0, -1.0, 0.0), 1.0, false, 1.0);
        assert!((vel2[(4, 4, 4)].y - 2.0).abs() < 1e-5, "{:?}", vel2[(4, 4, 4)]);
    }
    #[test] fn open_bound_and_reset() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.init_domain(1, "xXyYzZ", "", "", "", None);
        set_open_bound(&mut flags, 1, "x", TYPE_OUTFLOW | TYPE_EMPTY).unwrap();
        assert_eq!(flags[(1, 4, 4)], TYPE_OUTFLOW | TYPE_EMPTY);
        assert!(flags.is_obstacle(0, 0, 0)); // shared corner wall stays obstacle
        assert!(convert_desc_to_vec("q").is_err());
        let mut phi = RealGrid::new(size, true);
        phi.set_const(3.0);
        let mut real = RealGrid::new(size, true);
        real.set_const(5.0);
        let before = flags.data().to_vec();
        reset_outflow(&mut flags, Some(&mut phi), None, Some(&mut real), None, None);
        assert_eq!(phi[(1, 4, 4)], 0.5);
        assert_eq!(real[(1, 4, 4)], 0.0);
        assert!(flags[(1, 4, 4)] & TYPE_FLUID == 0 && flags[(1, 4, 4)] & TYPE_EMPTY != 0);
        let _ = before;
    }
    #[test] fn inflow_wall_dissolve() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = fluid_flags(9);
        let mut vel = VecGrid::mac_new(size, true);
        set_inflow_bcs(&mut vel, "x", Vec3::new(1.0, 2.0, 3.0)).unwrap();
        assert_eq!(vel[(0, 4, 4)], Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(vel[(1, 4, 4)], Vec3::new(1.0, 2.0, 3.0));
        assert!(set_inflow_bcs(&mut vel, "w", Vec3::ZERO).is_err());
        // wall BC with stick neighbor zeroes tangential components
        flags.set(3, 4, 4, TYPE_STICK | TYPE_OBSTACLE);
        vel.set(4, 4, 4, Vec3::new(1.0, 2.0, 3.0));
        kn_set_wall_bcs(&flags, &mut vel, None);
        assert_eq!(vel[(4, 4, 4)].y, 0.0);
        // dissolve log falloff
        let mut dens = RealGrid::new(size, true);
        dens.set_const(1.0);
        let mut heat = RealGrid::new(size, true);
        heat.set_const(2.0);
        dissolve_smoke(&flags, &mut dens, Some(&mut heat), None, None, None, 5, true);
        assert!((dens[(4, 4, 4)] - 0.8).abs() < 1e-6);
        assert!((heat[(4, 4, 4)] - 1.6).abs() < 1e-6);
        dissolve_smoke(&flags, &mut dens, None, None, None, None, 5, false);
        assert!((dens[(4, 4, 4)] - 0.6).abs() < 1e-6);
    }
    #[test] fn confinement_smoke() {
        let size = Vec3i::new(9, 9, 9);
        let flags = fluid_flags(9);
        let mut vel = VecGrid::mac_new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            vel.set(i, j, k, Vec3::new(0.0, (i as Real - 4.0) * 0.3, 0.0));
        } } }
        vorticity_confinement(&mut vel, &flags, 1.5, None);
        assert!(vel.data().iter().all(|v| v.is_valid()));
        let mut force = VecGrid::new(size, true);
        force.set_const(Vec3::new(1.0, 2.0, 3.0));
        let mut vel2 = VecGrid::mac_new(size, true);
        set_initial_velocity(&flags, &mut vel2, &force);
        assert!(vel2.data().iter().all(|v| v.is_valid()));
    }
}