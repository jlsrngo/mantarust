//! Port of upstream source/movingobs.h + movingobs.cpp.

use crate::general::Error;
use crate::grid::{cell_type::*, FlagGrid, VecGrid};
use crate::kernel;
use crate::levelset::levelset_new;
use crate::particle::{BasicParticleSystem};
use crate::shapes::{apply_to_grid, Shape};
use crate::vectorbase::{Real, Vec3, Vec3i};
use std::sync::atomic::{AtomicI32, Ordering};

static S_ID_CNT: AtomicI32 = AtomicI32::new(10);

/// Upstream class MovingObstacle.
pub struct MovingObstacle {
    shapes: Vec<Box<dyn Shape>>,
    empty_type: i32,
    id: i32,
}
impl MovingObstacle {
    /// Upstream MovingObstacle(parent, emptyType=TypeEmpty).
    pub fn new(empty_type: i32) -> Result<Self, Error> {
        let cnt = S_ID_CNT.fetch_add(1, Ordering::SeqCst);
        let id = 1 << cnt;
        if cnt + 1 > 15 {
            return Err(Error::new("currently only 5 separate moving obstacles supported (are you generating them in a loop?)"));
        }
        Ok(Self { shapes: Vec::new(), empty_type, id })
    }
    pub fn obstacle_id(&self) -> i32 { self.id }
    pub fn empty_type(&self) -> i32 { self.empty_type }
    pub fn add(&mut self, shape: Box<dyn Shape>) { self.shapes.push(shape); }
    pub fn add_typed<S: Shape + 'static>(&mut self, shape: S) { self.shapes.push(Box::new(shape)); }

    /// Upstream moveLinear(t, t0, t1, p0, p1, flags, vel, smooth=true).
    /// dt replaces getParent()->getDt().
    pub fn move_linear(&mut self, t: Real, t0: Real, t1: Real, p0: Vec3, p1: Vec3, flags: &mut FlagGrid, vel: &mut VecGrid, smooth: bool, dt: Real) {
        let mut alpha = (t - t0) / (t1 - t0);
        if alpha < 0.0 || alpha > 1.0 { return; }
        let mut v = (p1 - p0) / ((t1 - t0) * dt);
        if smooth {
            v *= 6.0 * (alpha - alpha * alpha);
            alpha = alpha * alpha * (3.0 - 2.0 * alpha);
        }
        let pos = alpha * p1 + (1.0 - alpha) * p0;
        for s in self.shapes.iter_mut() { s.set_center(pos); }
        for cell in flags.data_mut().iter_mut() {
            if *cell & self.id != 0 { *cell = self.empty_type; }
        }
        for s in self.shapes.iter() {
            apply_to_grid(s.as_ref(), flags, TYPE_OBSTACLE | self.id, None);
        }
        let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
        for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
            let cur = flags.get(i, j, k) & self.id != 0;
            let cell = vel.get_mut(i, j, k);
            if cur || (flags.get(i - 1, j, k) & self.id) != 0 { cell.x = v.x; }
            if cur || (flags.get(i, j - 1, k) & self.id) != 0 { cell.y = v.y; }
            if cur || (flags.get(i, j, k - 1) & self.id) != 0 { cell.z = v.z; }
        }
    }

    /// Upstream projectOutside(flags, flip) (reinitMarching with TypeReserved).
    pub fn project_outside(&self, flags: &FlagGrid, parts: &mut BasicParticleSystem) {
        let size = flags.get_size();
        let mut levelset = levelset_new(size, flags.is_3d());
        for idx in 0..levelset.len() {
            levelset.data_mut()[idx] = if flags.is_obstacle_idx(idx as crate::general::IndexInt) { -0.5 } else { 0.5 };
        }
        levelset.reinit_marching(flags, 6.0, None, true, false, TYPE_RESERVED);
        let mut gradient = VecGrid::new(size, flags.is_3d());
        crate::commonkernels::gradient_op(&mut gradient, &levelset);
        parts.project_outside(&gradient);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::particle::PDELETE;
    use crate::shapes::BoxShape;
    #[test] fn move_linear_flags_vel() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY);
        let mut vel = VecGrid::mac_new(size, true);
        let mut mo = MovingObstacle::new(TYPE_EMPTY).unwrap();
        let id = mo.obstacle_id();
        assert!(id & TYPE_OBSTACLE == 0);
        mo.add_typed(BoxShape::from_p0_p1(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0)));
        mo.move_linear(0.5, 0.0, 1.0, Vec3::new(2.0, 4.5, 4.5), Vec3::new(6.0, 4.5, 4.5), &mut flags, &mut vel, false, 0.1);
        assert!(flags.count_cells(TYPE_OBSTACLE | id, 0, None) > 0);
        assert_eq!(flags[(4, 4, 4)] & id, id);
        assert!(vel[(4, 4, 4)].x.abs() > 1.0, "{:?}", vel[(4, 4, 4)]); // v=(p1-p0)/(1*0.1)=40
        // outside the time window: no-op (flags unchanged)
        let before: Vec<i32> = flags.data().to_vec();
        mo.move_linear(2.0, 0.0, 1.0, Vec3::new(2.0, 4.5, 4.5), Vec3::new(6.0, 4.5, 4.5), &mut flags, &mut vel, false, 0.1);
        assert_eq!(flags.data(), &before[..]);
        // smooth at midpoint: alpha stays 0.5, velocity factor 6*0.25=1.5
        let mut mo2 = MovingObstacle::new(TYPE_EMPTY).unwrap();
        mo2.add_typed(BoxShape::from_p0_p1(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0)));
        let mut flags2 = FlagGrid::flag_new(size, true);
        flags2.set_const(TYPE_EMPTY);
        let mut vel2 = VecGrid::mac_new(size, true);
        mo2.move_linear(0.5, 0.0, 1.0, Vec3::new(2.0, 4.5, 4.5), Vec3::new(6.0, 4.5, 4.5), &mut flags2, &mut vel2, true, 1.0);
        assert_eq!(flags2[(4, 4, 4)] & mo2.obstacle_id(), mo2.obstacle_id());
        assert!((vel2[(4, 4, 4)].x - 6.0).abs() < 1e-4, "{:?}", vel2[(4, 4, 4)]); // 4 * 1.5
    }
    #[test] fn project_outside_particles() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY);
        flags.set(4, 4, 4, TYPE_OBSTACLE);
        let mo = MovingObstacle::new(TYPE_EMPTY).unwrap();
        let mut parts = BasicParticleSystem::basic_new();
        parts.add_particle(Vec3::new(4.5, 4.5, 4.5)); // inside obstacle cell
        let _ = PDELETE;
        mo.project_outside(&flags, &mut parts);
        assert!(parts.data[0].pos.is_valid());
    }
}