//! Port of upstream source/plugin/fire.cpp.
//! Faithful bug: upstream calls clamp(density,0,1) and discards the
//! result, so density is NOT clamped.

use crate::grid::RealGrid;
use crate::kernel;
use crate::vectorbase::{Real, Vec3, VECTOR_EPSILON};

/// Upstream KnProcessBurn kernel (bnd=1).
#[allow(clippy::too_many_arguments)]
pub fn kn_process_burn(fuel: &mut RealGrid, density: &mut RealGrid, react: &mut RealGrid, red: Option<&mut RealGrid>, green: Option<&mut RealGrid>, blue: Option<&mut RealGrid>, heat: Option<&mut RealGrid>, burning_rate: Real, flame_smoke: Real, ignition_temp: Real, max_temp: Real, dt: Real, flame_smoke_color: Vec3) {
    let (sx, sy, sz, is3) = (fuel.get_size_x(), fuel.get_size_y(), fuel.get_size_z(), fuel.is_3d());
    let (mut red, mut green, mut blue, mut heat) = (red, green, blue, heat);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let orig_fuel = *fuel.get(i, j, k);
        let orig_smoke = *density.get(i, j, k);
        let mut flame = 0.0f32;
        let mut fv = fuel.get(i, j, k) - burning_rate * dt;
        if fv < 0.0 { fv = 0.0; }
        fuel.set(i, j, k, fv);
        if orig_fuel > VECTOR_EPSILON {
            let rv = react.get(i, j, k) * (fv / orig_fuel);
            react.set(i, j, k, rv);
            flame = rv.sqrt();
        } else {
            react.set(i, j, k, 0.0);
        }
        let mut smoke_emit = if orig_fuel < 1.0 { (1.0 - orig_fuel) * 0.5 } else { 0.0 };
        smoke_emit = (smoke_emit + 0.5) * (orig_fuel - fv) * 0.1 * flame_smoke;
        let new_density = *density.get(i, j, k) + smoke_emit;
        density.set(i, j, k, new_density);
        // upstream: clamp(density,0,1) result discarded (kept faithful)
        if let Some(h) = heat.as_deref_mut() {
            if flame != 0.0 {
                h.set(i, j, k, (1.0 - flame) * ignition_temp + flame * max_temp);
            }
        }
        if smoke_emit > VECTOR_EPSILON {
            let smoke_factor = new_density / (orig_smoke + smoke_emit);
            if let Some(r) = red.as_deref_mut() {
                let v = (*r.get(i, j, k) + flame_smoke_color.x * smoke_emit) * smoke_factor;
                r.set(i, j, k, v);
            }
            if let Some(g) = green.as_deref_mut() {
                let v = (*g.get(i, j, k) + flame_smoke_color.y * smoke_emit) * smoke_factor;
                g.set(i, j, k, v);
            }
            if let Some(b) = blue.as_deref_mut() {
                let v = (*b.get(i, j, k) + flame_smoke_color.z * smoke_emit) * smoke_factor;
                b.set(i, j, k, v);
            }
        }
    }
}

/// Upstream processBurn (dt explicit).
#[allow(clippy::too_many_arguments)]
pub fn process_burn(fuel: &mut RealGrid, density: &mut RealGrid, react: &mut RealGrid, red: Option<&mut RealGrid>, green: Option<&mut RealGrid>, blue: Option<&mut RealGrid>, heat: Option<&mut RealGrid>, burning_rate: Real, flame_smoke: Real, ignition_temp: Real, max_temp: Real, dt: Real, flame_smoke_color: Vec3) {
    kn_process_burn(fuel, density, react, red, green, blue, heat, burning_rate, flame_smoke, ignition_temp, max_temp, dt, flame_smoke_color);
}

/// Upstream KnUpdateFlame kernel (bnd=1).
pub fn kn_update_flame(react: &RealGrid, flame: &mut RealGrid) {
    let (sx, sy, sz, is3) = (react.get_size_x(), react.get_size_y(), react.get_size_z(), react.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let rv = *react.get(i, j, k);
        flame.set(i, j, k, if rv > 0.0 { rv.sqrt() } else { 0.0 });
    }
}
/// Upstream updateFlame.
pub fn update_flame(react: &RealGrid, flame: &mut RealGrid) {
    kn_update_flame(react, flame);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vectorbase::Vec3i;

    fn grids() -> (RealGrid, RealGrid, RealGrid) {
        let size = Vec3i::new(5, 5, 5);
        (RealGrid::new(size, true), RealGrid::new(size, true), RealGrid::new(size, true))
    }

    #[test] fn burn_exact() {
        let (mut fuel, mut dens, mut react) = grids();
        fuel.set(2, 2, 2, 1.0);
        dens.set(2, 2, 2, 0.2);
        react.set(2, 2, 2, 0.25);
        fuel.set(1, 1, 1, 0.0);
        dens.set(1, 1, 1, 0.5);
        react.set(1, 1, 1, 0.9);
        fuel.set(3, 3, 3, 0.5);
        dens.set(3, 3, 3, 0.999);
        react.set(3, 3, 3, 0.64);
        fuel.set(0, 0, 0, 1.0);
        dens.set(0, 0, 0, 0.3);
        react.set(0, 0, 0, 0.25);
        let size = fuel.get_size();
        let (mut red, mut green, mut blue, mut heat) = (RealGrid::new(size, true), RealGrid::new(size, true), RealGrid::new(size, true), RealGrid::new(size, true));
        heat.set_const(9.0);
        process_burn(&mut fuel, &mut dens, &mut react, Some(&mut red), Some(&mut green), Some(&mut blue), Some(&mut heat), 0.75, 1.0, 1.25, 1.75, 0.1, Vec3::splat(0.7));
        // cell A
        assert!((fuel[(2, 2, 2)] - 0.925).abs() < 1e-7);
        assert!((react[(2, 2, 2)] - 0.23125).abs() < 1e-7);
        assert!((dens[(2, 2, 2)] - 0.20375).abs() < 1e-7, "{}", dens[(2, 2, 2)]);
        let flame = 0.23125f32.sqrt();
        assert!((heat[(2, 2, 2)] - ((1.0 - flame) * 1.25 + flame * 1.75)).abs() < 1e-6);
        assert!((red[(2, 2, 2)] - 0.002625).abs() < 1e-7, "{}", red[(2, 2, 2)]);
        // cell B: no fuel
        assert_eq!(fuel[(1, 1, 1)], 0.0);
        assert_eq!(react[(1, 1, 1)], 0.0);
        assert_eq!(dens[(1, 1, 1)], 0.5);
        assert_eq!(heat[(1, 1, 1)], 9.0);
        assert_eq!(red[(1, 1, 1)], 0.0);
        // cell C: density exceeds 1 (upstream clamp discarded)
        assert!((dens[(3, 3, 3)] - 1.004625).abs() < 1e-6, "{}", dens[(3, 3, 3)]);
        assert!((react[(3, 3, 3)] - 0.544).abs() < 1e-6);
        // boundary cell untouched (bnd=1)
        assert_eq!(fuel[(0, 0, 0)], 1.0);
        assert_eq!(react[(0, 0, 0)], 0.25);
    }

    #[test] fn update_flame_exact() {
        let (react, mut flame, _) = grids();
        let mut react = react;
        react.set(2, 2, 2, 0.25);
        react.set(1, 1, 1, 0.0);
        react.set(3, 3, 3, -1.0);
        flame.set_const(7.0);
        update_flame(&react, &mut flame);
        assert_eq!(flame[(2, 2, 2)], 0.5);
        assert_eq!(flame[(1, 1, 1)], 0.0);
        assert_eq!(flame[(3, 3, 3)], 0.0);
        assert_eq!(flame[(0, 0, 0)], 7.0);
    }
}