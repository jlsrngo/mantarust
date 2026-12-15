//! Port of upstream source/plugin/ptsplugins.cpp.
//! Note: upstream KERNEL(pts) bodies here do not check isActive, so
//! inactive particles are updated too (kept faithful).

use crate::grid::{cell_type::*, FlagGrid};
use crate::particle::{BasicParticleSystem, ParticleDataImpl};
use crate::vectorbase::{Real, Vec3};

/// Upstream KnAddForcePvel kernel.
pub fn kn_add_force_pvel(v: &mut ParticleDataImpl<Vec3>, da: Vec3, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    for idx in 0..v.data.len() {
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        v.data[idx] += da;
    }
}
/// Upstream addForcePvel.
pub fn add_force_pvel(vel: &mut ParticleDataImpl<Vec3>, a: Vec3, dt: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    kn_add_force_pvel(vel, a * dt, ptype, exclude);
}

/// Upstream KnUpdateVelocityFromDeltaPos kernel.
pub fn kn_update_velocity_from_delta_pos(parts: &BasicParticleSystem, v: &mut ParticleDataImpl<Vec3>, x_prev: &ParticleDataImpl<Vec3>, over_dt: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    for idx in 0..parts.size() as usize {
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        v.data[idx] = (parts.data[idx].pos - x_prev.data[idx]) * over_dt;
    }
}
/// Upstream updateVelocityFromDeltaPos.
pub fn update_velocity_from_delta_pos(parts: &BasicParticleSystem, vel: &mut ParticleDataImpl<Vec3>, x_prev: &ParticleDataImpl<Vec3>, dt: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    kn_update_velocity_from_delta_pos(parts, vel, x_prev, 1.0 / dt, ptype, exclude);
}

/// Upstream KnStepEuler kernel.
pub fn kn_step_euler(parts: &mut BasicParticleSystem, v: &ParticleDataImpl<Vec3>, dt: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    for idx in 0..parts.size() as usize {
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        parts.data[idx].pos += v.data[idx] * dt;
    }
}
/// Upstream eulerStep (dt explicit; upstream solver dt).
pub fn euler_step(parts: &mut BasicParticleSystem, vel: &ParticleDataImpl<Vec3>, dt: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
    kn_step_euler(parts, vel, dt, ptype, exclude);
}

/// Upstream KnSetPartType kernel.
pub fn kn_set_part_type(ptype: &mut ParticleDataImpl<i32>, parts: &BasicParticleSystem, mark: i32, stype: i32, flags: &FlagGrid, cflag: i32) {
    for idx in 0..parts.size() as usize {
        let pos = parts.data[idx].pos;
        if flags.is_in_bounds_vec3(pos, 0) && (flags.get_at(pos) & cflag) != 0 && (ptype.data[idx] & stype) != 0 {
            ptype.data[idx] = mark;
        }
    }
}
/// Upstream setPartType.
pub fn set_part_type(parts: &BasicParticleSystem, ptype: &mut ParticleDataImpl<i32>, mark: i32, stype: i32, flags: &FlagGrid, cflag: i32) {
    kn_set_part_type(ptype, parts, mark, stype, flags, cflag);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::particle::{PdataInt, PdataVec3};
    use crate::vectorbase::Vec3i;

    fn parts_with(n: usize) -> BasicParticleSystem {
        let mut p = BasicParticleSystem::basic_new();
        for i in 0..n {
            p.add_particle(Vec3::new(1.0 + i as Real, 1.0, 1.0));
        }
        p
    }

    #[test] fn forces_exact() {
        let mut vel = PdataVec3::from_data(vec![Vec3::ZERO, Vec3::ZERO]);
        add_force_pvel(&mut vel, Vec3::new(0.0, -10.0, 0.0), 0.1, None, 0);
        assert_eq!(vel.data[0], Vec3::new(0.0, -1.0, 0.0));
        let ptype = PdataInt::from_data(vec![4, 0]);
        add_force_pvel(&mut vel, Vec3::new(5.0, 0.0, 0.0), 1.0, Some(&ptype), 4);
        assert_eq!(vel.data[0], Vec3::new(0.0, -1.0, 0.0));
        assert_eq!(vel.data[1], Vec3::new(5.0, -1.0, 0.0));
    }

    #[test] fn velocity_from_delta_exact() {
        let mut parts = parts_with(2);
        parts.set_pos(0, Vec3::new(2.0, 1.0, 1.0));
        let x_prev = PdataVec3::from_data(vec![Vec3::new(1.0, 1.0, 1.0), Vec3::new(2.0, 1.0, 1.0)]);
        let mut vel = PdataVec3::from_data(vec![Vec3::ZERO, Vec3::ZERO]);
        update_velocity_from_delta_pos(&parts, &mut vel, &x_prev, 0.5, None, 0);
        assert_eq!(vel.data[0], Vec3::new(2.0, 0.0, 0.0));
        assert_eq!(vel.data[1], Vec3::ZERO);
    }

    #[test] fn euler_and_type_exact() {
        let mut parts = parts_with(2);
        let _ = parts.kill(1);
        let vel = PdataVec3::from_data(vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 2.0, 0.0)]);
        euler_step(&mut parts, &vel, 0.5, None, 0);
        assert_eq!(parts.get_pos(0), Vec3::new(1.5, 1.0, 1.0));
        // faithful upstream: inactive particle is stepped too
        assert_eq!(parts.get_pos(1), Vec3::new(2.0, 2.0, 1.0));
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_INFLOW);
        parts.set_pos(0, Vec3::new(4.5, 4.5, 4.5));
        parts.set_pos(1, Vec3::new(100.0, 4.5, 4.5));
        let mut ptype = PdataInt::from_data(vec![TYPE_INFLOW, TYPE_INFLOW]);
        set_part_type(&parts, &mut ptype, TYPE_OUTFLOW, TYPE_INFLOW, &flags, TYPE_INFLOW);
        assert_eq!(ptype.data[0], TYPE_OUTFLOW);
        assert_eq!(ptype.data[1], TYPE_INFLOW);
    }
}