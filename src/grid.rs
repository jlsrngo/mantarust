//! Port of upstream source/grid.h/.cpp — part 5a: GridBase only.
//!
//! Upstream GridBase gets size/dx/3D from its FluidSolver parent and
//! Grid<T>'s constructor computes mStrideZ = is2D ? 0 : sx*sy and
//! mDx = 1/max(size). FluidSolver is roadmap step 12, so here size and
//! is_3d are constructor parameters with exactly those derived values.
//! Debug-only index checks (DEBUG_ONLY in C++) are explicit here:
//! check_index returns Err with the upstream message text.
//! Remaining grid.h parts (Grid<T> storage, MACGrid, FlagGrid,
//! compound ops, I/O) follow as separate small commits.

use crate::general::{Error, IndexInt};
use crate::vectorbase::{Real, Vec3, Vec3i};

/// Upstream GridBase::GridType values (bit-combinable; MAC sets
/// TypeMAC|TypeVec3, FlagGrid sets TypeFlags|TypeInt).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum GridType {
    TypeNone = 0,
    TypeReal = 1,
    TypeInt = 2,
    TypeVec3 = 4,
    TypeMAC = 8,
    TypeLevelset = 16,
    TypeFlags = 32,
}
impl GridType {
    pub const fn as_i32(self) -> i32 { self as i32 }
}
/// Combined type value as upstream's cast: (TypeMAC | TypeVec3).
pub const TYPE_MAC_VEC3: i32 = GridType::TypeMAC.as_i32() | GridType::TypeVec3.as_i32();
/// Combined type value: (TypeFlags | TypeInt).
pub const TYPE_FLAGS_INT: i32 = GridType::TypeFlags.as_i32() | GridType::TypeInt.as_i32();

/// Upstream class GridBase (without PbClass/FluidSolver parent, see module doc).
#[derive(Debug, Clone, PartialEq)]
pub struct GridBase {
    m_type: i32,
    m_size: Vec3i,
    m_dx: Real,
    m_3d: bool,
    /// Precomputed Z shift (2D compatibility: 0 for 2D grids).
    m_stride_z: IndexInt,
    /// Upstream PbClass name, used in checkIndex messages; "" by default.
    pub name: String,
}
impl GridBase {
    /// Mirrors Grid<T> construction from the solver: size/is_3d from the
    /// (future) FluidSolver, mStrideZ = is2D ? 0 : sx*sy, mDx = 1/max(size).
    pub fn new(size: Vec3i, is_3d: bool) -> Self {
        let m_stride_z = if is_3d { size.x as IndexInt * size.y as IndexInt } else { 0 };
        Self {
            m_type: GridType::TypeNone.as_i32(),
            m_dx: 1.0 / size.max() as Real,
            m_size: size,
            m_stride_z,
            m_3d: is_3d,
            name: String::new(),
        }
    }
    pub fn set_type(&mut self, t: i32) { self.m_type = t; }

    pub fn get_size_x(&self) -> i32 { self.m_size.x }
    pub fn get_size_y(&self) -> i32 { self.m_size.y }
    pub fn get_size_z(&self) -> i32 { self.m_size.z }
    pub fn get_size(&self) -> Vec3i { self.m_size }
    pub fn get_stride_x(&self) -> IndexInt { 1 }
    pub fn get_stride_y(&self) -> IndexInt { self.m_size.x as IndexInt }
    pub fn get_stride_z(&self) -> IndexInt { self.m_stride_z }
    pub fn get_dx(&self) -> Real { self.m_dx }
    pub fn get_type(&self) -> i32 { self.m_type }
    pub fn is_3d(&self) -> bool { self.m_3d }
    /// Upstream grid4d compatibility: GridBase is never 4D.
    pub fn is_4d(&self) -> bool { false }
    pub fn get_size_t(&self) -> i32 { 1 }
    pub fn get_stride_t(&self) -> i32 { 0 }

    /// Upstream checkIndex(i,j,k) (errMsg throw -> Err here).
    pub fn check_index(&self, i: i32, j: i32, k: i32) -> Result<(), Error> {
        if i < 0 || j < 0 || k < 0 || i >= self.m_size.x || j >= self.m_size.y || k >= self.m_size.z {
            return Err(Error::new(format!("Grid {} dim {} : index {},{},{} out of bound ", self.name, self.m_size, i, j, k)));
        }
        Ok(())
    }
    /// Upstream checkIndex(idx).
    pub fn check_index_flat(&self, idx: IndexInt) -> Result<(), Error> {
        let total = self.m_size.x as IndexInt * self.m_size.y as IndexInt * self.m_size.z as IndexInt;
        if idx < 0 || idx >= total {
            return Err(Error::new(format!("Grid {} dim {} : index {} out of bound ", self.name, self.m_size, idx)));
        }
        Ok(())
    }
    /// Upstream isInBounds(pos) (no boundary shrink).
    pub fn is_in_bounds(&self, p: Vec3i) -> bool {
        p.x >= 0 && p.y >= 0 && p.z >= 0 && p.x < self.m_size.x && p.y < self.m_size.y && p.z < self.m_size.z
    }
    /// Upstream isInBounds(pos, bnd); in 2D z must be exactly 0.
    pub fn is_in_bounds_bnd(&self, p: Vec3i, bnd: i32) -> bool {
        let mut ret = p.x >= bnd && p.y >= bnd && p.x < self.m_size.x - bnd && p.y < self.m_size.y - bnd;
        if self.m_3d { ret &= p.z >= bnd && p.z < self.m_size.z - bnd; } else { ret &= p.z == 0; }
        ret
    }
    /// Upstream isInBounds(Vec3 pos, bnd=0) via toVec3i truncation.
    pub fn is_in_bounds_vec3(&self, p: Vec3, bnd: i32) -> bool {
        self.is_in_bounds_bnd(Vec3i::new(p.x as i32, p.y as i32, p.z as i32), bnd)
    }
    /// Upstream isInBounds(idx).
    pub fn is_in_bounds_idx(&self, idx: IndexInt) -> bool {
        let total = self.m_size.x as IndexInt * self.m_size.y as IndexInt * self.m_size.z as IndexInt;
        idx >= 0 && idx < total
    }
    /// Upstream index(i,j,k): i + sx*j + strideZ*k (no check; see check_index).
    pub fn index(&self, i: i32, j: i32, k: i32) -> IndexInt {
        i as IndexInt + self.m_size.x as IndexInt * j as IndexInt + self.m_stride_z * k as IndexInt
    }
    pub fn index_pos(&self, pos: Vec3i) -> IndexInt { self.index(pos.x, pos.y, pos.z) }
    /// Upstream 4d-compat index(i,j,k,unused) = index(i,j,k).
    pub fn index_4d(&self, i: i32, j: i32, k: i32, _t: i32) -> IndexInt { self.index(i, j, k) }
    /// Upstream isInBounds(i,j,k,t,bnd): false unless t==0.
    pub fn is_in_bounds_4d(&self, i: i32, j: i32, k: i32, t: i32, bnd: i32) -> bool {
        if t != 0 { return false; }
        self.is_in_bounds_bnd(Vec3i::new(i, j, k), bnd)
    }
}

/// Upstream calcGridSizeFactor(s1, s2) (grid.h free helper).
pub fn calc_grid_size_factor(s1: Vec3i, s2: Vec3i) -> Vec3 {
    Vec3::new(s1.x as Real / s2.x as Real, s1.y as Real / s2.y as Real, s1.z as Real / s2.z as Real)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn dims_strides_dx() {
        let g = GridBase::new(Vec3i::new(4, 3, 2), true);
        assert_eq!(g.get_size_x(), 4); assert_eq!(g.get_size_y(), 3); assert_eq!(g.get_size_z(), 2);
        assert_eq!(g.get_stride_x(), 1); assert_eq!(g.get_stride_y(), 4); assert_eq!(g.get_stride_z(), 12);
        assert!((g.get_dx() - 0.25).abs() < 1e-6);
        assert!(g.is_3d()); assert!(!g.is_4d()); assert_eq!(g.get_size_t(), 1); assert_eq!(g.get_stride_t(), 0);
        let g2 = GridBase::new(Vec3i::new(4, 3, 1), false);
        assert_eq!(g2.get_stride_z(), 0);
        assert_eq!(g2.get_type(), GridType::TypeNone.as_i32());
    }
    #[test] fn indexing() {
        let g = GridBase::new(Vec3i::new(4, 3, 2), true);
        assert_eq!(g.index(1, 2, 1), 21);
        assert_eq!(g.index_pos(Vec3i::new(1, 2, 1)), 21);
        assert_eq!(g.index_4d(1, 2, 1, 7), 21);
        let g2 = GridBase::new(Vec3i::new(4, 3, 1), false);
        assert_eq!(g2.index(1, 2, 0), 9);
    }
    #[test] fn bounds_and_checks() {
        let g = GridBase::new(Vec3i::new(4, 3, 2), true);
        assert!(g.is_in_bounds(Vec3i::new(3, 2, 1)));
        assert!(!g.is_in_bounds(Vec3i::new(4, 0, 0)));
        assert!(!g.is_in_bounds_bnd(Vec3i::new(1, 1, 1), 1)); // z range 1..1 empty for size_z=2
        let gb = GridBase::new(Vec3i::new(5, 5, 5), true);
        assert!(gb.is_in_bounds_bnd(Vec3i::new(1, 1, 1), 1));
        assert!(!g.is_in_bounds_bnd(Vec3i::new(0, 1, 1), 1));
        assert!(g.is_in_bounds_idx(23)); assert!(!g.is_in_bounds_idx(24)); assert!(!g.is_in_bounds_idx(-1));
        assert!(g.check_index(1, 1, 1).is_ok());
        let e = g.check_index(9, 0, 0).unwrap_err();
        assert!(e.0.contains("out of bound"), "{}", e.0);
        assert!(g.check_index_flat(23).is_ok()); assert!(g.check_index_flat(24).is_err());
        let g2 = GridBase::new(Vec3i::new(4, 3, 1), false);
        assert!(g2.is_in_bounds_bnd(Vec3i::new(1, 1, 0), 1));
        assert!(!g2.is_in_bounds_bnd(Vec3i::new(1, 1, 1), 1)); // 2D: z must be 0
        assert!(g2.is_in_bounds_vec3(Vec3::new(1.9, 1.2, 0.0), 1));
        assert!(g2.is_in_bounds_4d(1, 1, 0, 0, 1)); assert!(!g2.is_in_bounds_4d(1, 1, 0, 1, 1));
    }
    #[test] fn types_and_factor() {
        assert_eq!(TYPE_MAC_VEC3, 12);
        assert_eq!(TYPE_FLAGS_INT, 34);
        let f = calc_grid_size_factor(Vec3i::new(10, 5, 4), Vec3i::new(20, 5, 2));
        assert_eq!(f, Vec3::new(0.5, 1.0, 2.0));
    }
}