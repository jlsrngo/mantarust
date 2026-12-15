//! Port of upstream source/plugin/apic.cpp (Affine Particle-In-Cell).
//! Flat-index stencil arithmetic follows upstream exactly, including
//! its unchecked indexing (upstream TODO: check index for safety).

use crate::general::clamp as scalar_clamp;
use crate::grid::{FlagGrid, VecGrid};
use crate::particle::{BasicParticleSystem, ParticleDataImpl};
use crate::vectorbase::{dot, Real, Vec3, Vec3i, VECTOR_EPSILON};

fn safe_divide_vec3(v: Vec3, d: Vec3) -> Vec3 {
    Vec3::new(
        if d.x != 0.0 { v.x / d.x } else { v.x },
        if d.y != 0.0 { v.y / d.y } else { v.y },
        if d.z != 0.0 { v.z / d.z } else { v.z },
    )
}

/// Upstream knApicMapLinearVec3ToMACGrid kernel (pts, single).
pub fn kn_apic_map_linear_vec3_to_mac_grid(parts: &BasicParticleSystem, mass: &mut VecGrid, vel: &mut VecGrid, part_vel: &ParticleDataImpl<Vec3>, cpx: &ParticleDataImpl<Vec3>, cpy: &ParticleDataImpl<Vec3>, cpz: &ParticleDataImpl<Vec3>, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    let (dx1, dy1, dz1) = (1i64, vel.base().get_stride_y(), vel.base().get_stride_z());
    let d_x = [0i64, dx1];
    let d_y = [0i64, dy1];
    let d_z = [0i64, dz1];
    // strides of the MAC grid being written (vg in upstream)
    let (dx1, dy1, dz1) = (vel.base().get_stride_x(), vel.base().get_stride_y(), vel.base().get_stride_z());
    let _ = (dx1, dy1, dz1);
    for idx in 0..parts.size() as usize {
        if !parts.is_active(idx as i64) { continue; }
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        let pos = parts.data[idx].pos;
        let vel_p = part_vel.data[idx];
        let fi = pos.x as i64;
        let fj = pos.y as i64;
        let fk = pos.z as i64;
        let ci = (pos.x - 0.5) as i64;
        let cj = (pos.y - 0.5) as i64;
        let ck = (pos.z - 0.5) as i64;
        let wfi = scalar_clamp(pos.x - fi as Real, 0.0, 1.0);
        let wfj = scalar_clamp(pos.y - fj as Real, 0.0, 1.0);
        let wfk = scalar_clamp(pos.z - fk as Real, 0.0, 1.0);
        let wci = scalar_clamp(pos.x - ci as Real - 0.5, 0.0, 1.0);
        let wcj = scalar_clamp(pos.y - cj as Real - 0.5, 0.0, 1.0);
        let wck = scalar_clamp(pos.z - ck as Real - 0.5, 0.0, 1.0);
        // u-face
        {
            let gidx = (fi * d_x[1] + cj * d_y[1] + ck * d_z[1]) as usize;
            let gpos = Vec3::new(fi as Real, cj as Real + 0.5, ck as Real + 0.5);
            let wi = [1.0 - wfi, wfi];
            let wj = [1.0 - wcj, wcj];
            let wk = [1.0 - wck, wck];
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        let w = wi[i] * wj[j] * wk[k];
                        let tidx = gidx + (d_x[i] + d_y[j] + d_z[k]) as usize;
                        mass.data_mut()[tidx].x += w;
                        let off = gpos + Vec3::new(i as Real, j as Real, k as Real) - pos;
                        vel.data_mut()[tidx].x += w * vel_p.x + w * dot(cpx.data[idx], off);
                    }
                }
            }
        }
        // v-face
        {
            let gidx = (ci * d_x[1] + fj * d_y[1] + ck * d_z[1]) as usize;
            let gpos = Vec3::new(ci as Real + 0.5, fj as Real, ck as Real + 0.5);
            let wi = [1.0 - wci, wci];
            let wj = [1.0 - wfj, wfj];
            let wk = [1.0 - wck, wck];
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        let w = wi[i] * wj[j] * wk[k];
                        let tidx = gidx + (d_x[i] + d_y[j] + d_z[k]) as usize;
                        mass.data_mut()[tidx].y += w;
                        let off = gpos + Vec3::new(i as Real, j as Real, k as Real) - pos;
                        vel.data_mut()[tidx].y += w * vel_p.y + w * dot(cpy.data[idx], off);
                    }
                }
            }
        }
        if !vel.is_3d() { continue; }
        // w-face
        {
            let gidx = (ci * d_x[1] + cj * d_y[1] + fk * d_z[1]) as usize;
            let gpos = Vec3::new(ci as Real + 0.5, cj as Real + 0.5, fk as Real);
            let wi = [1.0 - wci, wci];
            let wj = [1.0 - wcj, wcj];
            let wk = [1.0 - wfk, wfk];
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        let w = wi[i] * wj[j] * wk[k];
                        let tidx = gidx + (d_x[i] + d_y[j] + d_z[k]) as usize;
                        mass.data_mut()[tidx].z += w;
                        let off = gpos + Vec3::new(i as Real, j as Real, k as Real) - pos;
                        vel.data_mut()[tidx].z += w * vel_p.z + w * dot(cpz.data[idx], off);
                    }
                }
            }
        }
    }
}

/// Upstream apicMapPartsToMAC.
pub fn apic_map_parts_to_mac(flags: &FlagGrid, vel: &mut VecGrid, parts: &BasicParticleSystem, part_vel: &ParticleDataImpl<Vec3>, cpx: &ParticleDataImpl<Vec3>, cpy: &ParticleDataImpl<Vec3>, cpz: &ParticleDataImpl<Vec3>, mass_in: Option<&mut VecGrid>, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    let _ = flags;
    let mut owned_mass = VecGrid::new(vel.get_size(), vel.is_3d());
    let mass: &mut VecGrid = match mass_in {
        Some(m) => m,
        None => &mut owned_mass,
    };
    mass.clear();
    vel.clear();
    kn_apic_map_linear_vec3_to_mac_grid(parts, mass, vel, part_vel, cpx, cpy, cpz, ptype, exclude);
    mass.stomp(&Vec3::splat(VECTOR_EPSILON));
    for idx in 0..vel.len() {
        let v = vel.data()[idx];
        let m = mass.data()[idx];
        vel.data_mut()[idx] = safe_divide_vec3(v, m);
    }
}

/// Upstream knApicMapLinearMACGridToVec3 kernel (pts).
pub fn kn_apic_map_linear_mac_grid_to_vec3(part_vel: &mut ParticleDataImpl<Vec3>, cpx: &mut ParticleDataImpl<Vec3>, cpy: &mut ParticleDataImpl<Vec3>, cpz: &mut ParticleDataImpl<Vec3>, parts: &BasicParticleSystem, vg: &VecGrid, _flags: &FlagGrid, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    let d_x = [0i64, vg.base().get_stride_x()];
    let d_y = [0i64, vg.base().get_stride_y()];
    let d_z = [0i64, vg.base().get_stride_z()];
    let gw = [-1.0f32, 1.0f32];
    for idx in 0..parts.size() as usize {
        if !parts.is_active(idx as i64) { continue; }
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        part_vel.data[idx] = Vec3::ZERO;
        cpx.data[idx] = Vec3::ZERO;
        cpy.data[idx] = Vec3::ZERO;
        cpz.data[idx] = Vec3::ZERO;
        let pos = parts.data[idx].pos;
        let fi = pos.x as i64;
        let fj = pos.y as i64;
        let fk = pos.z as i64;
        let ci = (pos.x - 0.5) as i64;
        let cj = (pos.y - 0.5) as i64;
        let ck = (pos.z - 0.5) as i64;
        let wfi = scalar_clamp(pos.x - fi as Real, 0.0, 1.0);
        let wfj = scalar_clamp(pos.y - fj as Real, 0.0, 1.0);
        let wfk = scalar_clamp(pos.z - fk as Real, 0.0, 1.0);
        let wci = scalar_clamp(pos.x - ci as Real - 0.5, 0.0, 1.0);
        let wcj = scalar_clamp(pos.y - cj as Real - 0.5, 0.0, 1.0);
        let wck = scalar_clamp(pos.z - ck as Real - 0.5, 0.0, 1.0);
        // u
        {
            let gidx = fi * d_x[1] + cj * d_y[1] + ck * d_z[1];
            let wx = [1.0 - wfi, wfi];
            let wy = [1.0 - wcj, wcj];
            let wz = [1.0 - wck, wck];
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        let vidx = (gidx + d_x[i] + d_y[j] + d_z[k]) as usize;
                        let vgx = vg.data()[vidx].x;
                        part_vel.data[idx].x += wx[i] * wy[j] * wz[k] * vgx;
                        cpx.data[idx].x += gw[i] * wy[j] * wz[k] * vgx;
                        cpx.data[idx].y += wx[i] * gw[j] * wz[k] * vgx;
                        cpx.data[idx].z += wx[i] * wy[j] * gw[k] * vgx;
                    }
                }
            }
        }
        // v
        {
            let gidx = ci * d_x[1] + fj * d_y[1] + ck * d_z[1];
            let wx = [1.0 - wci, wci];
            let wy = [1.0 - wfj, wfj];
            let wz = [1.0 - wck, wck];
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        let vidx = (gidx + d_x[i] + d_y[j] + d_z[k]) as usize;
                        let vgy = vg.data()[vidx].y;
                        part_vel.data[idx].y += wx[i] * wy[j] * wz[k] * vgy;
                        cpy.data[idx].x += gw[i] * wy[j] * wz[k] * vgy;
                        cpy.data[idx].y += wx[i] * gw[j] * wz[k] * vgy;
                        cpy.data[idx].z += wx[i] * wy[j] * gw[k] * vgy;
                    }
                }
            }
        }
        if !vg.is_3d() { continue; }
        // w
        {
            let gidx = ci * d_x[1] + cj * d_y[1] + fk * d_z[1];
            let wx = [1.0 - wci, wci];
            let wy = [1.0 - wcj, wcj];
            let wz = [1.0 - wfk, wfk];
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        let vidx = (gidx + d_x[i] + d_y[j] + d_z[k]) as usize;
                        let vgz = vg.data()[vidx].z;
                        part_vel.data[idx].z += wx[i] * wy[j] * wz[k] * vgz;
                        cpz.data[idx].x += gw[i] * wy[j] * wz[k] * vgz;
                        cpz.data[idx].y += wx[i] * gw[j] * wz[k] * vgz;
                        cpz.data[idx].z += wx[i] * wy[j] * gw[k] * vgz;
                    }
                }
            }
        }
    }
}

/// Upstream apicMapMACGridToParts.
pub fn apic_map_mac_grid_to_parts(part_vel: &mut ParticleDataImpl<Vec3>, cpx: &mut ParticleDataImpl<Vec3>, cpy: &mut ParticleDataImpl<Vec3>, cpz: &mut ParticleDataImpl<Vec3>, parts: &BasicParticleSystem, vel: &VecGrid, flags: &FlagGrid, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    kn_apic_map_linear_mac_grid_to_vec3(part_vel, cpx, cpy, cpz, parts, vel, flags, ptype, exclude);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::particle::PdataVec3;

    fn setup(pos: Vec3, vp: Vec3, cp: Vec3) -> (BasicParticleSystem, PdataVec3, PdataVec3, PdataVec3, PdataVec3) {
        let mut parts = BasicParticleSystem::basic_new();
        parts.add_particle(pos);
        (
            parts,
            PdataVec3::from_data(vec![vp]),
            PdataVec3::from_data(vec![cp]),
            PdataVec3::from_data(vec![cp]),
            PdataVec3::from_data(vec![cp]),
        )
    }

    #[test] fn parts_to_mac_exact() {
        let size = Vec3i::new(9, 9, 9);
        let flags = FlagGrid::flag_new(size, true);
        // zero affine terms: pure PIC weights, single particle at cell center
        let (parts, vp, cpx, cpy, cpz) = setup(Vec3::new(4.5, 4.5, 4.5), Vec3::new(1.0, 2.0, 3.0), Vec3::ZERO);
        let mut vel = VecGrid::mac_new(size, true);
        apic_map_parts_to_mac(&flags, &mut vel, &parts, &vp, &cpx, &cpy, &cpz, None, None, 0);
        assert_eq!(vel[(4, 4, 4)], Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(vel[(5, 4, 4)].x, 1.0);
        assert_eq!(vel[(4, 5, 4)].y, 2.0);
        assert_eq!(vel[(4, 4, 5)].z, 3.0);
        assert_eq!(vel[(6, 4, 4)], Vec3::ZERO);
        assert_eq!(vel[(4, 6, 4)], Vec3::ZERO);
    }

    #[test] fn parts_to_mac_affine_exact() {
        let size = Vec3i::new(9, 9, 9);
        let flags = FlagGrid::flag_new(size, true);
        let (parts, vp, cpx, cpy, cpz) = setup(Vec3::new(4.5, 4.5, 4.5), Vec3::ZERO, Vec3::ZERO);
        let mut cpx2 = PdataVec3::from_data(vec![Vec3::new(2.0, 0.0, 0.0)]);
        let mut cpy2 = PdataVec3::from_data(vec![Vec3::new(0.0, 2.0, 0.0)]);
        let mut cpz2 = PdataVec3::from_data(vec![Vec3::new(0.0, 0.0, 2.0)]);
        let _ = (&cpx, &cpy, &cpz);
        let mut vel = VecGrid::mac_new(size, true);
        apic_map_parts_to_mac(&flags, &mut vel, &parts, &vp, &cpx2, &cpy2, &cpz2, None, None, 0);
        // hand-computed: offset +-0.5 along each axis times cp component (2)
        assert_eq!(vel[(4, 4, 4)], Vec3::new(-1.0, -1.0, -1.0));
        assert_eq!(vel[(5, 4, 4)].x, 1.0);
        assert_eq!(vel[(4, 5, 4)].y, 1.0);
        assert_eq!(vel[(4, 4, 5)].z, 1.0);
        let _ = (&mut cpx2, &mut cpy2, &mut cpz2);
    }

    #[test] fn mac_to_parts_constant_exact() {
        let size = Vec3i::new(9, 9, 9);
        let flags = FlagGrid::flag_new(size, true);
        let mut vel = VecGrid::mac_new(size, true);
        vel.set_const(Vec3::new(1.0, 2.0, 3.0));
        let (parts, _vp, _cpx, _cpy, _cpz) = setup(Vec3::new(4.5, 4.5, 4.5), Vec3::ZERO, Vec3::ZERO);
        let mut vp = PdataVec3::from_data(vec![Vec3::ZERO]);
        let mut cpx = PdataVec3::from_data(vec![Vec3::ZERO]);
        let mut cpy = PdataVec3::from_data(vec![Vec3::ZERO]);
        let mut cpz = PdataVec3::from_data(vec![Vec3::ZERO]);
        apic_map_mac_grid_to_parts(&mut vp, &mut cpx, &mut cpy, &mut cpz, &parts, &vel, &flags, None, 0);
        assert_eq!(vp.data[0], Vec3::new(1.0, 2.0, 3.0));
        // constant field: all affine coefficients vanish (gw sums cancel)
        assert_eq!(cpx.data[0], Vec3::ZERO);
        assert_eq!(cpy.data[0], Vec3::ZERO);
        assert_eq!(cpz.data[0], Vec3::ZERO);
        // general position: velocity still exact for constant field
        let (parts2, _a, _b, _c, _d) = setup(Vec3::new(4.3, 4.6, 4.4), Vec3::ZERO, Vec3::ZERO);
        apic_map_mac_grid_to_parts(&mut vp, &mut cpx, &mut cpy, &mut cpz, &parts2, &vel, &flags, None, 0);
        assert!((vp.data[0].x - 1.0).abs() < 1e-6 && (vp.data[0].y - 2.0).abs() < 1e-6 && (vp.data[0].z - 3.0).abs() < 1e-6, "{:?}", vp.data[0]);
    }

    #[test] fn inactive_and_excluded_skipped() {
        let size = Vec3i::new(9, 9, 9);
        let flags = FlagGrid::flag_new(size, true);
        let mut vel = VecGrid::mac_new(size, true);
        vel.set_const(Vec3::new(1.0, 2.0, 3.0));
        let (mut parts, _a, _b, _c, _d) = setup(Vec3::new(4.5, 4.5, 4.5), Vec3::ZERO, Vec3::ZERO);
        let sentinel = Vec3::new(9.0, 9.0, 9.0);
        let mut vp = PdataVec3::from_data(vec![sentinel]);
        let mut cpx = PdataVec3::from_data(vec![sentinel]);
        let mut cpy = PdataVec3::from_data(vec![sentinel]);
        let mut cpz = PdataVec3::from_data(vec![sentinel]);
        let _ = parts.kill(0);
        apic_map_mac_grid_to_parts(&mut vp, &mut cpx, &mut cpy, &mut cpz, &parts, &vel, &flags, None, 0);
        assert_eq!(vp.data[0], sentinel);
        assert_eq!(cpx.data[0], sentinel);
    }
}