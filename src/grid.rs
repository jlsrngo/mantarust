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

// ---------------------------------------------------------------------------
// Part 5b: Grid<T> storage (upstream Grid<T> in grid.h/.cpp).
// Deviations: owned Vec<T> instead of solver-managed pointer (no
// FluidSolver yet, roadmap step 12; no external-data mode), clear() fills
// T::default() instead of memset 0, copyFrom's assertMsg -> Err.
// Deferred: interpolation (util step), file I/O (fileio step), compound
// grid operators/norms/boundaries/permute (5c), MACGrid (5d), FlagGrid (5e).
// ---------------------------------------------------------------------------

use std::ops::{AddAssign, Deref, DerefMut, Index, IndexMut, Mul, MulAssign, SubAssign};

/// Upstream typeList<T>() helper: grid type marker per cell type.
pub trait GridCellType { const GRID_TYPE: i32; }
impl GridCellType for Real { const GRID_TYPE: i32 = GridType::TypeReal.as_i32(); }
impl GridCellType for i32 { const GRID_TYPE: i32 = GridType::TypeInt.as_i32(); }
impl GridCellType for Vec3 { const GRID_TYPE: i32 = GridType::TypeVec3.as_i32(); }

/// Upstream template<class T> class Grid : public GridBase.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid<T> {
    base: GridBase,
    data: Vec<T>,
}
impl<T> Deref for Grid<T> { type Target = GridBase; fn deref(&self) -> &GridBase { &self.base } }
impl<T> DerefMut for Grid<T> { fn deref_mut(&mut self) -> &mut GridBase { &mut self.base } }

impl<T: Clone + Default + GridCellType> Grid<T> {
    /// Upstream Grid(parent, show): zero-filled, type = typeList<T>().
    pub fn new(size: Vec3i, is_3d: bool) -> Self {
        let base = GridBase::new(size, is_3d);
        let n = total_cells(size);
        let mut g = Self { base, data: vec![T::default(); n] };
        g.base.set_type(T::GRID_TYPE);
        g
    }
}
impl<T> Grid<T> {
    /// Grid from an existing buffer (type marker left TypeNone; set via
    /// base_mut().set_type). Length must equal sx*sy*sz.
    pub fn from_vec(size: Vec3i, is_3d: bool, data: Vec<T>) -> Self {
        assert_eq!(data.len(), total_cells(size), "Grid::from_vec size mismatch");
        Self { base: GridBase::new(size, is_3d), data }
    }
    pub fn base(&self) -> &GridBase { &self.base }
    pub fn base_mut(&mut self) -> &mut GridBase { &mut self.base }
    pub fn data(&self) -> &[T] { &self.data }
    pub fn data_mut(&mut self) -> &mut Vec<T> { &mut self.data }
    pub fn len(&self) -> usize { self.data.len() }
    pub fn is_empty(&self) -> bool { self.data.is_empty() }

    /// Upstream get(i,j,k) / operator()(i,j,k).
    pub fn get(&self, i: i32, j: i32, k: i32) -> &T { &self.data[self.base.index(i, j, k) as usize] }
    pub fn get_mut(&mut self, i: i32, j: i32, k: i32) -> &mut T { let idx = self.base.index(i, j, k) as usize; &mut self.data[idx] }
    /// Upstream get(idx) / operator[](idx).
    pub fn get_idx(&self, idx: IndexInt) -> &T { &self.data[idx as usize] }
    pub fn get_idx_mut(&mut self, idx: IndexInt) -> &mut T { &mut self.data[idx as usize] }
    /// Upstream get(pos) / operator()(pos).
    pub fn get_pos(&self, pos: Vec3i) -> &T { self.get(pos.x, pos.y, pos.z) }
    pub fn get_pos_mut(&mut self, pos: Vec3i) -> &mut T { self.get_mut(pos.x, pos.y, pos.z) }
    /// Upstream set(i,j,k,val).
    pub fn set(&mut self, i: i32, j: i32, k: i32, val: T) { *self.get_mut(i, j, k) = val; }

    /// Upstream getGridType().
    pub fn get_grid_type(&self) -> i32 { self.base.get_type() }

    /// Upstream swap(): data pointers exchanged; dims must match.
    pub fn swap(&mut self, other: &mut Grid<T>) -> Result<(), Error> {
        if other.get_size() != self.get_size() {
            return Err(Error::new("Grid::swap(): Grid dimensions mismatch."));
        }
        std::mem::swap(&mut self.data, &mut other.data);
        Ok(())
    }
}
impl<T: Clone + Default> Grid<T> {
    /// Upstream clear(): all cells zero (memset in C++).
    pub fn clear(&mut self) { self.data.fill(T::default()); }
    /// Upstream setConst(T).
    pub fn set_const(&mut self, v: T) { self.data.fill(v); }
    /// Upstream copyFrom(a, copyType=true). Size mismatch -> Err
    /// (upstream assertMsg text).
    pub fn copy_from(&mut self, a: &Grid<T>, copy_type: bool) -> Result<(), Error> {
        if a.get_size() != self.get_size() {
            return Err(Error::new(format!("different grid resolutions {} vs {}", a.get_size(), self.get_size())));
        }
        self.data.clone_from(&a.data);
        if copy_type { self.base.set_type(a.get_type()); }
        Ok(())
    }
}
impl<T: Clone + AddAssign<T>> Grid<T> {
    /// Upstream addConst(T) (knGridAddConstReal).
    pub fn add_const(&mut self, v: T) { for c in self.data.iter_mut() { *c += v.clone(); } }
    /// Upstream add(a) (gridAdd).
    pub fn add(&mut self, a: &Grid<T>) { assert_eq!(a.len(), self.len(), "Grid::add size mismatch"); for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c += o.clone(); } }
}
impl<T: Clone + SubAssign<T>> Grid<T> {
    /// Upstream sub(a) (gridSub).
    pub fn sub(&mut self, a: &Grid<T>) { assert_eq!(a.len(), self.len(), "Grid::sub size mismatch"); for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c -= o.clone(); } }
}
impl<T: Clone + MulAssign<T>> Grid<T> {
    /// Upstream multConst(T) (knGridMultConst).
    pub fn mult_const(&mut self, v: T) { for c in self.data.iter_mut() { *c *= v.clone(); } }
    /// Upstream mult(a) (gridMult).
    pub fn mult(&mut self, a: &Grid<T>) { assert_eq!(a.len(), self.len(), "Grid::mult size mismatch"); for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c *= o.clone(); } }
}
impl<T: Clone + AddAssign<T>> Grid<T> where T: Mul<T, Output = T> {
    /// Upstream addScaled(a, factor) (gridScaledAdd; note upstream
    /// Grid::addScaled passes T factor despite the Real comment).
    pub fn add_scaled(&mut self, a: &Grid<T>, factor: T) { assert_eq!(a.len(), self.len(), "Grid::addScaled size mismatch"); for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c += factor.clone() * o.clone(); } }
}

impl<T> Index<usize> for Grid<T> { type Output = T; fn index(&self, i: usize) -> &T { &self.data[i] } }
impl<T> IndexMut<usize> for Grid<T> { fn index_mut(&mut self, i: usize) -> &mut T { &mut self.data[i] } }
impl<T> Index<(i32, i32, i32)> for Grid<T> { type Output = T; fn index(&self, ijk: (i32, i32, i32)) -> &T { self.get(ijk.0, ijk.1, ijk.2) } }
impl<T> IndexMut<(i32, i32, i32)> for Grid<T> { fn index_mut(&mut self, ijk: (i32, i32, i32)) -> &mut T { self.get_mut(ijk.0, ijk.1, ijk.2) } }

fn total_cells(size: Vec3i) -> usize {
    (size.x.max(0) as usize).checked_mul(size.y.max(0) as usize)
        .and_then(|n| n.checked_mul(size.z.max(0) as usize))
        .expect("grid size overflow")
}

/// Upstream PYTHON alias Grid<Real>.
pub type RealGrid = Grid<Real>;
/// Upstream PYTHON alias Grid<int>.
pub type IntGrid = Grid<i32>;
/// Upstream PYTHON alias Grid<Vec3>.
pub type VecGrid = Grid<Vec3>;

#[cfg(test)]
mod grid_storage_tests {
    use super::*;
    #[test] fn storage_access_and_layout() {
        let mut g = RealGrid::new(Vec3i::new(4, 3, 2), true);
        assert_eq!(g.len(), 24);
        assert_eq!(g.get_grid_type(), GridType::TypeReal.as_i32());
        assert_eq!(g.get_dx(), 0.25); // Deref to GridBase
        g.set(1, 2, 1, 7.5);
        assert_eq!(*g.get(1, 2, 1), 7.5);
        assert_eq!(g[21], 7.5); // x fastest: 1 + 4*2 + 12*1
        assert_eq!(g[(1, 2, 1)], 7.5);
        *g.get_pos_mut(Vec3i::new(0, 0, 0)) = 1.0;
        assert_eq!(g[0], 1.0);
        g.clear();
        assert!(g.data().iter().all(|v| *v == 0.0));
    }
    #[test] fn const_and_grid_ops() {
        let mut g = RealGrid::new(Vec3i::new(2, 2, 1), false);
        g.set_const(2.0); assert!(g.data().iter().all(|v| *v == 2.0));
        g.add_const(1.0); assert!(g.data().iter().all(|v| *v == 3.0));
        g.mult_const(2.0); assert!(g.data().iter().all(|v| *v == 6.0));
        let mut a = RealGrid::new(Vec3i::new(2, 2, 1), false);
        a.set_const(1.0);
        g.add(&a); assert!(g.data().iter().all(|v| *v == 7.0));
        g.sub(&a); assert!(g.data().iter().all(|v| *v == 6.0));
        g.mult(&a); assert!(g.data().iter().all(|v| *v == 6.0));
        g.add_scaled(&a, 4.0); assert!(g.data().iter().all(|v| *v == 10.0));
    }
    #[test] fn copy_from_and_swap() {
        let mut g = IntGrid::new(Vec3i::new(3, 3, 3), true);
        g.set_const(5); g.base_mut().set_type(99);
        let mut h = IntGrid::new(Vec3i::new(3, 3, 3), true);
        h.copy_from(&g, true).unwrap();
        assert_eq!(h.get_grid_type(), 99);
        h.copy_from(&g, false).unwrap();
        let mut other = IntGrid::new(Vec3i::new(2, 2, 2), true);
        assert!(h.copy_from(&other, true).is_err());
        assert!(h.swap(&mut other).is_err());
        let mut same = IntGrid::new(Vec3i::new(3, 3, 3), true);
        same.set_const(42);
        h.swap(&mut same).unwrap();
        assert!(h.data().iter().all(|v| *v == 42));
    }
    #[test] fn types_and_from_vec() {
        assert_eq!(VecGrid::new(Vec3i::new(2, 2, 1), false).get_grid_type(), 4);
        let g = Grid::<Real>::from_vec(Vec3i::new(2, 1, 1), false, vec![1.0, 2.0]);
        assert_eq!(g.get_grid_type(), 0);
        assert_eq!(*g.get(1, 0, 0), 2.0);
    }
}
// ---------------------------------------------------------------------------
// Part 5c: Grid<T> compound ops, reductions, boundaries, permute
// (upstream grid.h tail operators + grid.cpp kernels/methods).
// Deferred: MACGrid (5d), FlagGrid incl. countCells/getGridAvg (5e),
// getComponent/setComponent + MAC/levelset copies (with MAC/levelset),
// printGrid / I/O (later steps).
// ---------------------------------------------------------------------------

use crate::general::SafeDivide;
use crate::kernel;
use crate::vectorbase::{clamp_vec3, norm as vec_norm, norm_square};

/// Upstream stomp(T): cell below threshold -> 0 (componentwise for Vec3).
pub trait StompCell: Sized + Default + Clone { fn stomp(&mut self, th: &Self); }
impl StompCell for Real { fn stomp(&mut self, th: &Self) { if *self < *th { *self = 0.0; } } }
impl StompCell for i32 { fn stomp(&mut self, th: &Self) { if *self < *th { *self = 0; } } }
impl StompCell for Vec3 { fn stomp(&mut self, th: &Self) { if self.x < th.x { self.x = 0.0; } if self.y < th.y { self.y = 0.0; } if self.z < th.z { self.z = 0.0; } } }

/// Per-cell norms for L1/L2 (upstream norm/normSquare compat overloads).
pub trait GridNormCell: Clone { fn l1_part(&self) -> f64; fn l2_part(&self) -> f64; }
impl GridNormCell for Real { fn l1_part(&self) -> f64 { (*self as f64).abs() } fn l2_part(&self) -> f64 { let v = *self as f64; v * v } }
impl GridNormCell for i32 { fn l1_part(&self) -> f64 { (*self as f64).abs() } fn l2_part(&self) -> f64 { let v = *self as f64; v * v } }
impl GridNormCell for Vec3 { fn l1_part(&self) -> f64 { vec_norm(*self) as f64 } fn l2_part(&self) -> f64 { norm_square(*self) as f64 } }

impl<T: Clone + SafeDivide> Grid<T> {
    /// Upstream safeDivide(a): cellwise safeDivide (b!=0 ? a/b : a).
    pub fn safe_divide(&mut self, a: &Grid<T>) {
        assert_eq!(a.len(), self.len(), "Grid::safeDivide size mismatch");
        for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c = (*c).safe_divide(*o); }
    }
}
impl<T: StompCell> Grid<T> {
    /// Upstream stomp(threshold) (knGridStomp).
    pub fn stomp(&mut self, th: &T) { for c in self.data.iter_mut() { c.stomp(th); } }
}
impl<T: GridNormCell + Clone> Grid<T> {
    /// Upstream getL1(bnd=0) over FOR_IJKT_BND cells.
    pub fn get_l1(&self, bnd: i32) -> Real {
        let mut accu = 0f64;
        for (i, j, k) in kernel::for_ijk_bnd(self.get_size_x(), self.get_size_y(), self.get_size_z(), self.is_3d(), bnd) {
            accu += self.get(i, j, k).l1_part();
        }
        accu as Real
    }
    /// Upstream getL2(bnd=0) (sqrt of summed normSquare).
    pub fn get_l2(&self, bnd: i32) -> Real {
        let mut accu = 0f64;
        for (i, j, k) in kernel::for_ijk_bnd(self.get_size_x(), self.get_size_y(), self.get_size_z(), self.is_3d(), bnd) {
            accu += self.get(i, j, k).l2_part();
        }
        accu.sqrt() as Real
    }
}
impl<T: Clone> Grid<T> {
    /// Upstream setBound(value, boundaryWidth=1) Dirichlet (knSetBoundary).
    pub fn set_bound(&mut self, value: T, w: i32) {
        let (sx, sy, sz, is3) = (self.get_size_x(), self.get_size_y(), self.get_size_z(), self.is_3d());
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            let bnd = i <= w || i >= sx - 1 - w || j <= w || j >= sy - 1 - w || (is3 && (k <= w || k >= sz - 1 - w));
            if bnd { self.set(i, j, k, value.clone()); }
        }
    }
    /// Upstream setBoundNeumann(boundaryWidth=1) (knSetBoundaryNeumann),
    /// sequential in the same ascending i/j/k order as the C++ kernel.
    pub fn set_bound_neumann(&mut self, w: i32) {
        let (sx, sy, sz, is3) = (self.get_size_x(), self.get_size_y(), self.get_size_z(), self.is_3d());
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            let (mut si, mut sj, mut sk, mut set) = (i, j, k, false);
            if i <= w { si = w + 1; set = true; }
            if i >= sx - 1 - w { si = sx - 1 - w - 1; set = true; }
            if j <= w { sj = w + 1; set = true; }
            if j >= sy - 1 - w { sj = sy - 1 - w - 1; set = true; }
            if is3 {
                if k <= w { sk = w + 1; set = true; }
                if k >= sz - 1 - w { sk = sz - 1 - w - 1; set = true; }
            }
            if set { let v = self.get(si, sj, sk).clone(); self.set(i, j, k, v); }
        }
    }
    fn axes_valid(a0: i32, a1: i32, a2: i32) -> bool {
        !(a0 == a1 || a0 == a2 || a1 == a2 || a0 > 2 || a1 > 2 || a2 > 2 || a0 < 0 || a1 < 0 || a2 < 0)
    }
    fn permute_into(&self, out: &mut Grid<T>, a0: i32, a1: i32, a2: i32) {
        let pick = |axis: i32, i: i32, j: i32, k: i32| match axis { 0 => i, 1 => j, _ => k };
        for (i, j, k) in kernel::for_ijk(self.get_size_x(), self.get_size_y(), self.get_size_z(), self.is_3d()) {
            let v = self.get(i, j, k).clone();
            out.set(pick(a0, i, j, k), pick(a1, i, j, k), pick(a2, i, j, k), v);
        }
    }
    /// Upstream permuteAxes(a0,a1,a2): invalid axes silently no-op upstream
    /// (kept); non-cubic grid -> Err (upstream assertMsg "Grid must be cubic!").
    pub fn permute_axes(&mut self, a0: i32, a1: i32, a2: i32) -> Result<(), Error> {
        if !Self::axes_valid(a0, a1, a2) { return Ok(()); }
        let s = self.get_size();
        let cubic = if self.is_3d() { s.x == s.y && s.y == s.z } else { s.x == s.y };
        if !cubic { return Err(Error::new("Grid must be cubic!")); }
        let mut tmp = self.clone();
        self.permute_into(&mut tmp, a0, a1, a2);
        std::mem::swap(&mut self.data, &mut tmp.data);
        Ok(())
    }
    /// Upstream permuteAxesCopyToGrid(a0,a1,a2,out).
    pub fn permute_axes_copy_to_grid(&self, a0: i32, a1: i32, a2: i32, out: &mut Grid<T>) -> Result<(), Error> {
        if !Self::axes_valid(a0, a1, a2) { return Ok(()); }
        if self.get_grid_type() != out.get_grid_type() {
            return Err(Error::new("Grids must have same data type!"));
        }
        let (s, st) = (self.get_size(), out.get_size());
        let comp = |v: Vec3i, ax: i32| match ax { 0 => v.x, 1 => v.y, _ => v.z };
        if !(comp(st, a0) == s.x && comp(st, a1) == s.y && comp(st, a2) == s.z) {
            return Err(Error::new("Permuted grids must have the same dimensions!"));
        }
        self.permute_into(out, a0, a1, a2);
        Ok(())
    }
}

impl Grid<Real> {
    /// Upstream Grid<Real>::clamp(min,max).
    pub fn clamp(&mut self, min: Real, max: Real) { for c in self.data.iter_mut() { *c = crate::general::clamp(*c, min, max); } }
    /// Upstream join (knJoinReal).
    pub fn join(&mut self, a: &Grid<Real>, keep_max: bool) {
        assert_eq!(a.len(), self.len(), "join size mismatch");
        for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c = if keep_max { (*c).max(*o) } else { (*c).min(*o) }; }
    }
    /// Upstream getMax/getMin/getMaxAbs (Comp kernels; empty = +/-Real::MAX).
    pub fn get_max(&self) -> Real { self.data.iter().copied().fold(-f32::MAX, f32::max) }
    pub fn get_min(&self) -> Real { self.data.iter().copied().fold(f32::MAX, f32::min) }
    pub fn get_max_abs(&self) -> Real { self.get_min().abs().max(self.get_max().abs()) }
}
impl Grid<i32> {
    /// Upstream Grid<int>::clamp (T(min), T(max) truncation).
    pub fn clamp(&mut self, min: Real, max: Real) { for c in self.data.iter_mut() { *c = crate::general::clamp(*c, min as i32, max as i32); } }
    /// Upstream join (knJoinInt).
    pub fn join(&mut self, a: &Grid<i32>, keep_max: bool) {
        assert_eq!(a.len(), self.len(), "join size mismatch");
        for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c = if keep_max { (*c).max(*o) } else { (*c).min(*o) }; }
    }
    pub fn get_max(&self) -> Real { self.data.iter().copied().fold(i32::MIN, i32::max) as Real }
    pub fn get_min(&self) -> Real { self.data.iter().copied().fold(i32::MAX, i32::min) as Real }
    pub fn get_max_abs(&self) -> Real { self.get_min().abs().max(self.get_max().abs()) }
}
impl Grid<Vec3> {
    /// Upstream Grid<Vec3>::clamp (componentwise via splat T(min)/T(max)).
    pub fn clamp(&mut self, min: Real, max: Real) { for c in self.data.iter_mut() { *c = clamp_vec3(*c, Vec3::splat(min), Vec3::splat(max)); } }
    /// Upstream join (knJoinVec) — faithful: the C++ kernel assigns the
    /// winning normSquare (a Real) to the Vec3 cell, i.e. splat. Upstream bug.
    pub fn join(&mut self, a: &Grid<Vec3>, keep_max: bool) {
        assert_eq!(a.len(), self.len(), "join size mismatch");
        for (c, o) in self.data.iter_mut().zip(a.data.iter()) {
            let (a1, b1) = (norm_square(*c), norm_square(*o));
            *c = Vec3::splat(if keep_max { a1.max(b1) } else { a1.min(b1) });
        }
    }
    /// Upstream getMax: sqrt(max normSquare).
    pub fn get_max(&self) -> Real { self.data.iter().map(|v| norm_square(*v)).fold(-f32::MAX, f32::max).sqrt() }
    pub fn get_min(&self) -> Real { self.data.iter().map(|v| norm_square(*v)).fold(f32::MAX, f32::min).sqrt() }
    pub fn get_max_abs(&self) -> Real { self.get_max() }
}

/// Upstream gridMaxDiff (max |a-b| over all cells).
pub fn grid_max_diff(g1: &Grid<Real>, g2: &Grid<Real>) -> Real {
    let mut m = 0f64;
    for (i, j, k) in kernel::for_ijk(g1.get_size_x(), g1.get_size_y(), g1.get_size_z(), g1.is_3d()) {
        m = m.max((*g1.get(i, j, k) - *g2.get(i, j, k)).abs() as f64);
    }
    m as Real
}
/// Upstream gridMaxDiffInt.
pub fn grid_max_diff_int(g1: &Grid<i32>, g2: &Grid<i32>) -> Real {
    let mut m = 0f64;
    for (i, j, k) in kernel::for_ijk(g1.get_size_x(), g1.get_size_y(), g1.get_size_z(), g1.is_3d()) {
        m = m.max((*g1.get(i, j, k) as f64 - *g2.get(i, j, k) as f64).abs());
    }
    m as Real
}
/// Upstream gridMaxDiffVec3 (per-cell sum of |component diffs|, then max).
pub fn grid_max_diff_vec3(g1: &Grid<Vec3>, g2: &Grid<Vec3>) -> Real {
    let mut m = 0f64;
    for (i, j, k) in kernel::for_ijk(g1.get_size_x(), g1.get_size_y(), g1.get_size_z(), g1.is_3d()) {
        let (a, b) = (g1.get(i, j, k), g2.get(i, j, k));
        let d = (a.x as f64 - b.x as f64).abs() + (a.y as f64 - b.y as f64).abs() + (a.z as f64 - b.z as f64).abs();
        m = m.max(d);
    }
    m as Real
}

// Compound assignment operators (upstream grid.h operator+=/-=/...= ).
// Deviation: scalar /= divides directly (upstream multiplies by 1/a,
// which for int scalars truncates to 0 — not reproduced).
impl<T: Clone + AddAssign<T>> std::ops::AddAssign<Grid<T>> for Grid<T> { fn add_assign(&mut self, o: Grid<T>) { self.add(&o); } }
impl<T: Clone + SubAssign<T>> std::ops::SubAssign<Grid<T>> for Grid<T> { fn sub_assign(&mut self, o: Grid<T>) { self.sub(&o); } }
impl<T: Clone + MulAssign<T>> std::ops::MulAssign<Grid<T>> for Grid<T> { fn mul_assign(&mut self, o: Grid<T>) { self.mult(&o); } }
impl<T: Clone> std::ops::DivAssign<Grid<T>> for Grid<T> where T: std::ops::DivAssign<T> {
    fn div_assign(&mut self, o: Grid<T>) { assert_eq!(o.len(), self.len()); for (c, x) in self.data.iter_mut().zip(o.data.iter()) { *c /= x.clone(); } }
}
macro_rules! grid_scalar_assign {
    ($T:ty, $S:ty) => {
        impl std::ops::AddAssign<$S> for Grid<$T> where $T: std::ops::AddAssign<$S> { fn add_assign(&mut self, s: $S) { for c in self.data.iter_mut() { *c += s; } } }
        impl std::ops::SubAssign<$S> for Grid<$T> where $T: std::ops::SubAssign<$S> { fn sub_assign(&mut self, s: $S) { for c in self.data.iter_mut() { *c -= s; } } }
        impl std::ops::MulAssign<$S> for Grid<$T> where $T: std::ops::MulAssign<$S> { fn mul_assign(&mut self, s: $S) { for c in self.data.iter_mut() { *c *= s; } } }
        impl std::ops::DivAssign<$S> for Grid<$T> where $T: std::ops::DivAssign<$S> { fn div_assign(&mut self, s: $S) { for c in self.data.iter_mut() { *c /= s; } } }
    };
}
grid_scalar_assign!(Real, Real);
grid_scalar_assign!(i32, i32);
grid_scalar_assign!(Vec3, Real);

#[cfg(test)]
mod grid_ops_tests {
    use super::*;
    #[test] fn safe_clamp_stomp() {
        let mut g = RealGrid::new(Vec3i::new(3, 1, 1), false);
        g.set_const(6.0);
        let mut d = RealGrid::new(Vec3i::new(3, 1, 1), false); d.set_const(2.0); d.set(2, 0, 0, 0.0);
        g.safe_divide(&d); assert_eq!(g.data(), &[3.0, 3.0, 6.0][..]);
        g.clamp(0.0, 4.0); assert_eq!(g.data(), &[3.0, 3.0, 4.0][..]);
        g.stomp(&3.5); assert_eq!(g.data(), &[0.0, 0.0, 4.0][..]);
        let mut v = VecGrid::new(Vec3i::new(2, 1, 1), false);
        v.set(0, 0, 0, Vec3::new(-1.0, 5.0, 1.0)); v.set(1, 0, 0, Vec3::new(2.0, 2.0, 2.0));
        v.clamp(0.0, 4.0); assert_eq!(v[0], Vec3::new(0.0, 4.0, 1.0));
        v.stomp(&Vec3::new(0.5, 6.0, 1.5)); assert_eq!(v[0], Vec3::new(0.0, 0.0, 0.0)); assert_eq!(v[1], Vec3::new(2.0, 0.0, 2.0));
    }
    #[test] fn join_and_reductions() {
        let mut a = RealGrid::new(Vec3i::new(2, 1, 1), false); a.data_mut().clone_from_slice(&[1.0, 9.0]);
        let mut b = RealGrid::new(Vec3i::new(2, 1, 1), false); b.data_mut().clone_from_slice(&[5.0, 2.0]);
        a.join(&b, true); assert_eq!(a.data(), &[5.0, 9.0][..]);
        a.join(&b, false); assert_eq!(a.data(), &[5.0, 2.0][..]);
        assert_eq!(a.get_max(), 5.0); assert_eq!(a.get_min(), 2.0); assert_eq!(a.get_max_abs(), 5.0);
        let mut va = VecGrid::new(Vec3i::new(2, 1, 1), false);
        va.set(0, 0, 0, Vec3::new(3.0, 4.0, 0.0)); va.set(1, 0, 0, Vec3::new(1.0, 0.0, 0.0));
        let vb = va.clone(); va.join(&vb, true);
        assert_eq!(va[0], Vec3::splat(25.0)); // upstream knJoinVec splat bug, faithful
        let mut vv = VecGrid::new(Vec3i::new(2, 1, 1), false);
        vv.set(0, 0, 0, Vec3::new(3.0, 4.0, 0.0)); vv.set(1, 0, 0, Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(vv.get_max(), 5.0); assert_eq!(vv.get_min(), 1.0);
        let empty = RealGrid::from_vec(Vec3i::new(0, 0, 0), false, vec![]);
        assert_eq!(empty.get_max(), -f32::MAX); assert_eq!(empty.get_min(), f32::MAX);
    }
    #[test] fn l1_l2_maxdiff() {
        let mut g = RealGrid::new(Vec3i::new(3, 3, 3), true); g.set_const(2.0);
        assert_eq!(g.get_l1(1), 2.0);
        assert!((g.get_l2(1) - 2.0).abs() < 1e-6);
        assert_eq!(g.get_l1(0), 54.0);
        let h = RealGrid::new(Vec3i::new(3, 3, 3), true);
        assert_eq!(grid_max_diff(&g, &h), 2.0);
        let mut vg = VecGrid::new(Vec3i::new(1, 1, 1), false); vg.set_const(Vec3::new(1.0, -2.0, 3.0));
        let vh = VecGrid::new(Vec3i::new(1, 1, 1), false);
        assert_eq!(grid_max_diff_vec3(&vg, &vh), 6.0);
    }
    #[test] fn bounds_dirichlet_neumann() {
        let mut g = RealGrid::new(Vec3i::new(4, 4, 4), true);
        g.set_bound(9.0, 0);
        assert_eq!(g[(0, 0, 0)], 9.0); assert_eq!(g[(3, 3, 3)], 9.0); assert_eq!(g[(1, 1, 1)], 0.0);
        let mut n = RealGrid::new(Vec3i::new(4, 4, 4), true);
        n.set(1, 1, 1, 5.0); n.set(2, 2, 2, 7.0);
        n.set_bound_neumann(0);
        assert_eq!(n[(0, 1, 1)], 5.0);
        assert_eq!(n[(3, 2, 2)], 7.0);
        assert_eq!(n[(1, 1, 1)], 5.0);
    }
    #[test] fn permute() {
        let mut g = RealGrid::new(Vec3i::new(2, 2, 2), true);
        g.set(1, 0, 0, 7.0);
        g.permute_axes(2, 1, 0).unwrap();
        assert_eq!(g[(0, 0, 1)], 7.0);
        g.permute_axes(0, 0, 1).unwrap();
        assert_eq!(g[(0, 0, 1)], 7.0);
        let mut nc = RealGrid::new(Vec3i::new(3, 2, 2), true);
        assert!(nc.permute_axes(1, 0, 2).is_err());
        let src = RealGrid::new(Vec3i::new(2, 3, 1), false);
        let mut out = RealGrid::new(Vec3i::new(3, 2, 1), false);
        out.base_mut().set_type(src.get_grid_type());
        src.permute_axes_copy_to_grid(1, 0, 2, &mut out).unwrap();
        let mut bad = RealGrid::new(Vec3i::new(2, 3, 1), false);
        assert!(src.permute_axes_copy_to_grid(1, 0, 2, &mut bad).is_err());
    }
    #[test] fn compound_assign() {
        let mut g = RealGrid::new(Vec3i::new(2, 1, 1), false); g.set_const(4.0);
        let mut a = RealGrid::new(Vec3i::new(2, 1, 1), false); a.set_const(2.0);
        g += a.clone(); assert_eq!(g[0], 6.0);
        g -= a.clone(); assert_eq!(g[0], 4.0);
        g *= a.clone(); assert_eq!(g[0], 8.0);
        g /= a; assert_eq!(g[0], 4.0);
        g += 1.0; assert_eq!(g[0], 5.0);
        g *= 2.0; assert_eq!(g[0], 10.0);
    }
}
// ---------------------------------------------------------------------------
// Part 5d: MACGrid + interpolated access + MAC<->Vec3 copies
// (upstream MACGrid in grid.h, kn* kernels + copy/resample in grid.cpp).
// Rust has no override: MAC interpolation is mac_get_interpolated*.
// Levelset copies deferred to the levelset step.
// ---------------------------------------------------------------------------

use crate::interpol::{self, CubicCell, InterpCell};

impl<T: Clone + InterpCell> Grid<T> {
    /// Upstream getInterpolated(pos) (cell-centered trilinear).
    pub fn get_interpolated(&self, pos: Vec3) -> T {
        interpol::interpol(self.data(), self.get_size(), self.get_stride_z() as i32, pos)
    }
    /// Upstream setInterpolated(pos, val, sumBuffer).
    pub fn set_interpolated(&mut self, pos: Vec3, val: T, sum: &mut Grid<Real>) {
        let (size, z) = (self.get_size(), self.get_stride_z() as i32);
        interpol::set_interpol(&mut self.data, size, z, pos, val, &mut sum.data);
    }
}
impl<T: Clone + CubicCell> Grid<T> {
    /// Upstream getInterpolatedHi(pos, order): 1=linear, 2=cubic,
    /// other -> Err (upstream assertMsg "Unknown interpolation order").
    pub fn get_interpolated_hi(&self, pos: Vec3, order: i32) -> Result<T, Error> {
        let (size, z) = (self.get_size(), self.get_stride_z() as i32);
        match order {
            1 => Ok(interpol::interpol(self.data(), size, z, pos)),
            2 => Ok(interpol::interpol_cubic(self.data(), size, z, pos)),
            _ => Err(Error::new(format!("Unknown interpolation order {}", order))),
        }
    }
}

/// Upstream PYTHON class MACGrid : public Grid<Vec3> (type TypeMAC|TypeVec3).
pub type MACGrid = Grid<Vec3>;

impl Grid<Vec3> {
    /// Upstream MACGrid(parent, show) constructor (type marker 12).
    pub fn mac_new(size: Vec3i, is_3d: bool) -> Self {
        let mut g = Self::new(size, is_3d);
        g.base_mut().set_type(TYPE_MAC_VEC3);
        g
    }
    fn at(&self, idx: IndexInt) -> Vec3 { self.data()[idx as usize] }
    /// Upstream getCentered(i,j,k).
    pub fn get_centered(&self, i: i32, j: i32, k: i32) -> Vec3 {
        let idx = self.base.index(i, j, k);
        let mut v = Vec3::new(0.5 * (self.at(idx).x + self.at(idx + 1).x), 0.5 * (self.at(idx).y + self.at(idx + self.get_size_x() as IndexInt).y), 0.0);
        if self.is_3d() { v.z = 0.5 * (self.at(idx).z + self.at(idx + self.get_stride_z()).z); }
        v
    }
    pub fn get_centered_pos(&self, pos: Vec3i) -> Vec3 { self.get_centered(pos.x, pos.y, pos.z) }
    /// Upstream getAtMACX(i,j,k).
    pub fn get_at_mac_x(&self, i: i32, j: i32, k: i32) -> Vec3 {
        let idx = self.base.index(i, j, k);
        let sx = self.get_size_x() as IndexInt;
        let mut v = Vec3::new(self.at(idx).x, 0.25 * (self.at(idx).y + self.at(idx - 1).y + self.at(idx + sx).y + self.at(idx + sx - 1).y), 0.0);
        if self.is_3d() { let sz = self.get_stride_z(); v.z = 0.25 * (self.at(idx).z + self.at(idx - 1).z + self.at(idx + sz).z + self.at(idx + sz - 1).z); }
        v
    }
    /// Upstream getAtMACY(i,j,k).
    pub fn get_at_mac_y(&self, i: i32, j: i32, k: i32) -> Vec3 {
        let idx = self.base.index(i, j, k);
        let sx = self.get_size_x() as IndexInt;
        let mut v = Vec3::new(0.25 * (self.at(idx).x + self.at(idx - sx).x + self.at(idx + 1).x + self.at(idx + 1 - sx).x), self.at(idx).y, 0.0);
        if self.is_3d() { let sz = self.get_stride_z(); v.z = 0.25 * (self.at(idx).z + self.at(idx - sx).z + self.at(idx + sz).z + self.at(idx + sz - sx).z); }
        v
    }
    /// Upstream getAtMACZ(i,j,k) (all components always computed).
    pub fn get_at_mac_z(&self, i: i32, j: i32, k: i32) -> Vec3 {
        let idx = self.base.index(i, j, k);
        let (sx, sz) = (self.get_size_x() as IndexInt, self.get_stride_z());
        Vec3::new(
            0.25 * (self.at(idx).x + self.at(idx - sz).x + self.at(idx + 1).x + self.at(idx + 1 - sz).x),
            0.25 * (self.at(idx).y + self.at(idx - sz).y + self.at(idx + sx).y + self.at(idx + sx - sz).y),
            self.at(idx).z)
    }
    /// Upstream MACGrid::getInterpolated (interpolMAC; named mac_* in Rust).
    pub fn mac_get_interpolated(&self, pos: Vec3) -> Vec3 {
        interpol::interpol_mac(self.data(), self.get_size(), self.get_stride_z() as i32, pos)
    }
    /// Upstream MACGrid::setInterpolated (setInterpolMAC).
    pub fn mac_set_interpolated(&mut self, pos: Vec3, val: Vec3, sum: &mut [Vec3]) {
        let (size, z) = (self.get_size(), self.get_stride_z() as i32);
        interpol::set_interpol_mac(&mut self.data, size, z, pos, val, sum);
    }
    /// Upstream getInterpolatedHi for MAC (order 1 linear / 2 cubic).
    pub fn mac_get_interpolated_hi(&self, pos: Vec3, order: i32) -> Result<Vec3, Error> {
        let (size, z) = (self.get_size(), self.get_stride_z() as i32);
        match order {
            1 => Ok(interpol::interpol_mac(self.data(), size, z, pos)),
            2 => Ok(interpol::interpol_cubic_mac(self.data(), size, z, pos)),
            _ => Err(Error::new(format!("Unknown interpolation order {}", order))),
        }
    }
    /// Upstream getInterpolatedComponent<comp> Hi (order 1 linear, 2 cubic).
    pub fn mac_get_interpolated_component(&self, comp: usize, pos: Vec3, order: i32) -> Result<Real, Error> {
        match order {
            1 => Ok(interpol::interpol_component(self.data(), self.get_size(), self.get_stride_z() as i32, pos, comp)),
            2 => Ok(self.mac_get_interpolated_hi(pos, 2)?[comp]),
            _ => Err(Error::new(format!("Unknown interpolation order {}", order))),
        }
    }
    /// Upstream setBoundMAC(value, boundaryWidth, normalOnly=false).
    pub fn set_bound_mac(&mut self, value: Vec3, w: i32, normal_only: bool) {
        let (sx, sy, sz, is3) = (self.get_size_x(), self.get_size_y(), self.get_size_z(), self.is_3d());
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            let cell = self.get_mut(i, j, k);
            if normal_only {
                if i <= w || i >= sx - w { cell.x = value.x; }
                if j <= w || j >= sy - w { cell.y = value.y; }
                if is3 && (k <= w || k >= sz - w) { cell.z = value.z; }
            } else {
                if i <= w || i >= sx - w || j <= w - 1 || j >= sy - 1 - w || (is3 && (k <= w - 1 || k >= sz - 1 - w)) { cell.x = value.x; }
                if i <= w - 1 || i >= sx - 1 - w || j <= w || j >= sy - w || (is3 && (k <= w - 1 || k >= sz - 1 - w)) { cell.y = value.y; }
                if i <= w - 1 || i >= sx - 1 - w || j <= w - 1 || j >= sy - 1 - w || (is3 && (k <= w || k >= sz - w)) { cell.z = value.z; }
            }
        }
    }
}

/// Upstream copyMacToVec3 / convertMacToVec3 (deprecated alias, debMsg 1).
pub fn copy_mac_to_vec3(source: &Grid<Vec3>, target: &mut Grid<Vec3>) {
    assert_eq!(source.len(), target.len());
    target.data_mut().clone_from_slice(source.data());
}
pub fn convert_mac_to_vec3(source: &Grid<Vec3>, target: &mut Grid<Vec3>) {
    crate::deb_msg!(1, "Deprecated - do not use convertMacToVec3... use copyMacToVec3 instead");
    copy_mac_to_vec3(source, target);
}
/// Upstream resampleVec3ToMac (bnd=1 kernel; boundary cells untouched).
pub fn resample_vec3_to_mac(source: &Grid<Vec3>, target: &mut Grid<Vec3>) {
    let is3 = target.is_3d();
    for (i, j, k) in kernel::for_ijk_bnd(source.get_size_x(), source.get_size_y(), source.get_size_z(), is3, 1) {
        let c = source.get(i, j, k);
        let cell = target.get_mut(i, j, k);
        cell.x = 0.5 * (source.get(i - 1, j, k).x + c.x);
        cell.y = 0.5 * (source.get(i, j - 1, k).y + c.y);
        if is3 { cell.z = 0.5 * (source.get(i, j, k - 1).z + c.z); }
    }
}
/// Upstream resampleMacToVec3 (bnd=1, getCentered).
pub fn resample_mac_to_vec3(source: &Grid<Vec3>, target: &mut Grid<Vec3>) {
    for (i, j, k) in kernel::for_ijk_bnd(source.get_size_x(), source.get_size_y(), source.get_size_z(), source.is_3d(), 1) {
        let v = source.get_centered(i, j, k);
        target.set(i, j, k, v);
    }
}
/// Upstream copyVec3ToReal.
pub fn copy_vec3_to_real(source: &Grid<Vec3>, tx: &mut Grid<Real>, ty: &mut Grid<Real>, tz: &mut Grid<Real>) {
    for (c, o) in tx.data_mut().iter_mut().zip(source.data().iter()) { *c = o.x; }
    for (c, o) in ty.data_mut().iter_mut().zip(source.data().iter()) { *c = o.y; }
    for (c, o) in tz.data_mut().iter_mut().zip(source.data().iter()) { *c = o.z; }
}
/// Upstream copyRealToVec3.
pub fn copy_real_to_vec3(sx: &Grid<Real>, sy: &Grid<Real>, sz: &Grid<Real>, target: &mut Grid<Vec3>) {
    for (i, (x, y)) in sx.data().iter().zip(sy.data().iter()).enumerate() {
        target.data_mut()[i] = Vec3::new(*x, *y, sz.data()[i]);
    }
}

#[cfg(test)]
mod mac_tests {
    use super::*;
    fn lin_mac() -> Grid<Vec3> {
        let mut g = Grid::mac_new(Vec3i::new(4, 4, 4), true);
        for k in 0..3 { for j in 0..4 { for i in 0..4 { g.set(i, j, k, Vec3::new(i as Real, j as Real, k as Real)); } } }
        for j in 0..4 { for i in 0..4 { g.set(i, j, 3, Vec3::new(i as Real, j as Real, 3.0)); } }
        g
    }
    #[test] fn mac_type_and_samples() {
        let g = lin_mac();
        assert_eq!(g.get_grid_type(), TYPE_MAC_VEC3);
        let c = g.get_centered(1, 1, 1);
        assert!((c.x - 1.5).abs() < 1e-6 && (c.y - 1.5).abs() < 1e-6 && (c.z - 1.5).abs() < 1e-6, "{c}");
        let ax = g.get_at_mac_x(2, 1, 1);
        assert!((ax.x - 2.0).abs() < 1e-6, "{ax}");
        let ay = g.get_at_mac_y(1, 2, 1);
        assert!((ay.y - 2.0).abs() < 1e-6, "{ay}");
        let az = g.get_at_mac_z(1, 1, 2);
        assert!((az.z - 2.0).abs() < 1e-6, "{az}");
        let cg = Grid::mac_new(Vec3i::new(4, 4, 4), true);
        let mut cg2 = cg.clone(); cg2.set_const(Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(cg2.get_centered(1, 1, 1), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(cg2.get_at_mac_x(1, 1, 1), Vec3::new(1.0, 2.0, 3.0));
    }
    #[test] fn mac_interp_access() {
        let mut g = Grid::mac_new(Vec3i::new(4, 4, 4), true);
        g.set_const(Vec3::new(1.0, 2.0, 3.0));
        let v = g.mac_get_interpolated(Vec3::new(1.3, 1.7, 0.9));
        assert!((v.x - 1.0).abs() < 1e-5 && (v.y - 2.0).abs() < 1e-5 && (v.z - 3.0).abs() < 1e-5, "{v}");
        assert_eq!(g.mac_get_interpolated_hi(Vec3::new(1.0, 1.0, 1.0), 2).unwrap(), v * 0.0 + Vec3::new(1.0, 2.0, 3.0));
        assert!(g.mac_get_interpolated_hi(Vec3::new(1.0, 1.0, 1.0), 3).is_err());
        assert!((g.mac_get_interpolated_component(1, Vec3::new(1.0, 1.0, 1.0), 1).unwrap() - 2.0).abs() < 1e-5);
        let mut sum = vec![Vec3::ZERO; 64];
        g.mac_set_interpolated(Vec3::new(1.5, 1.5, 1.5), Vec3::new(4.0, 4.0, 4.0), &mut sum);
        let tx: Real = sum.iter().map(|c| c.x).sum();
        assert!((tx - 1.0).abs() < 1e-5, "{tx}");
        let mut rg = RealGrid::new(Vec3i::new(4, 4, 4), true);
        let mut rsum = RealGrid::new(Vec3i::new(4, 4, 4), true);
        rg.set_interpolated(Vec3::new(0.5, 0.5, 0.5), 2.0, &mut rsum);
        assert!((rg[0] - 2.0).abs() < 1e-6);
        assert_eq!(rg.get_interpolated_hi(Vec3::new(0.5, 0.5, 0.5), 1).unwrap(), 2.0);
    }
    #[test] fn mac_bound_and_resample() {
        let mut g = Grid::mac_new(Vec3i::new(5, 5, 5), true);
        g.set_bound_mac(Vec3::new(9.0, 9.0, 9.0), 1, true);
        assert_eq!(g[(0, 2, 2)].x, 9.0);
        assert_eq!(g[(2, 0, 2)].y, 9.0);
        assert_eq!(g[(2, 2, 0)].z, 9.0);
        assert_eq!(g[(2, 2, 2)], Vec3::ZERO);
        let src = lin_mac();
        let mut tgt = Grid::<Vec3>::new(Vec3i::new(4, 4, 4), true);
        resample_mac_to_vec3(&src, &mut tgt);
        assert_eq!(tgt[(1, 1, 1)], src.get_centered(1, 1, 1));
        let mut mac = Grid::mac_new(Vec3i::new(4, 4, 4), true);
        resample_vec3_to_mac(&src, &mut mac);
        let cell = mac[(2, 1, 1)];
        assert!((cell.x - 1.5).abs() < 1e-6, "{cell}"); // 0.5*(src(1,1,1).x + src(2,1,1).x)
        let mut cp = Grid::<Vec3>::new(Vec3i::new(4, 4, 4), true);
        copy_mac_to_vec3(&src, &mut cp);
        assert_eq!(cp.data(), src.data());
        let (mut tx, mut ty, mut tz) = (RealGrid::new(Vec3i::new(4, 4, 4), true), RealGrid::new(Vec3i::new(4, 4, 4), true), RealGrid::new(Vec3i::new(4, 4, 4), true));
        copy_vec3_to_real(&src, &mut tx, &mut ty, &mut tz);
        assert_eq!(tx[(2, 1, 1)], 2.0); assert_eq!(ty[(2, 1, 1)], 1.0);
        let mut back = Grid::<Vec3>::new(Vec3i::new(4, 4, 4), true);
        copy_real_to_vec3(&tx, &ty, &tz, &mut back);
        assert_eq!(back.data(), src.data());
    }
}
// ---------------------------------------------------------------------------
// Part 5e: FlagGrid (upstream FlagGrid in grid.h/.cpp).
// Deferred: updateFromLevelset (levelset step 10).
// ---------------------------------------------------------------------------

/// Upstream FlagGrid::CellType values.
pub mod cell_type {
    pub const TYPE_NONE: i32 = 0;
    pub const TYPE_FLUID: i32 = 1;
    pub const TYPE_OBSTACLE: i32 = 2;
    pub const TYPE_EMPTY: i32 = 4;
    pub const TYPE_INFLOW: i32 = 8;
    pub const TYPE_OUTFLOW: i32 = 16;
    pub const TYPE_OPEN: i32 = 32;
    pub const TYPE_STICK: i32 = 64;
    /// Internal, for fast marching.
    pub const TYPE_RESERVED: i32 = 256;
}
use cell_type::*;

/// Upstream PYTHON class FlagGrid : public Grid<int> (type TypeFlags|TypeInt).
pub type FlagGrid = Grid<i32>;

impl Grid<i32> {
    /// Upstream FlagGrid(parent, dim=3, show) (type marker 34; the C++
    /// dim argument is unused there — dimensionality comes from the solver).
    pub fn flag_new(size: Vec3i, is_3d: bool) -> Self {
        let mut g = Self::new(size, is_3d);
        g.base_mut().set_type(TYPE_FLAGS_INT);
        g
    }
    /// Upstream getAt(pos) (truncating cast).
    pub fn get_at(&self, pos: Vec3) -> i32 { *self.get(pos.x as i32, pos.y as i32, pos.z as i32) }

    pub fn is_obstacle_idx(&self, idx: IndexInt) -> bool { self.get_idx(idx) & TYPE_OBSTACLE != 0 }
    pub fn is_obstacle(&self, i: i32, j: i32, k: i32) -> bool { *self.get(i, j, k) & TYPE_OBSTACLE != 0 }
    pub fn is_obstacle_pos(&self, p: Vec3i) -> bool { self.is_obstacle(p.x, p.y, p.z) }
    pub fn is_obstacle_at(&self, p: Vec3) -> bool { self.get_at(p) & TYPE_OBSTACLE != 0 }
    pub fn is_fluid_idx(&self, idx: IndexInt) -> bool { self.get_idx(idx) & TYPE_FLUID != 0 }
    pub fn is_fluid(&self, i: i32, j: i32, k: i32) -> bool { *self.get(i, j, k) & TYPE_FLUID != 0 }
    pub fn is_fluid_pos(&self, p: Vec3i) -> bool { self.is_fluid(p.x, p.y, p.z) }
    pub fn is_fluid_at(&self, p: Vec3) -> bool { self.get_at(p) & TYPE_FLUID != 0 }
    pub fn is_inflow_idx(&self, idx: IndexInt) -> bool { self.get_idx(idx) & TYPE_INFLOW != 0 }
    pub fn is_inflow(&self, i: i32, j: i32, k: i32) -> bool { *self.get(i, j, k) & TYPE_INFLOW != 0 }
    pub fn is_inflow_pos(&self, p: Vec3i) -> bool { self.is_inflow(p.x, p.y, p.z) }
    pub fn is_inflow_at(&self, p: Vec3) -> bool { self.get_at(p) & TYPE_INFLOW != 0 }
    pub fn is_empty_idx(&self, idx: IndexInt) -> bool { self.get_idx(idx) & TYPE_EMPTY != 0 }
    pub fn is_empty_cell(&self, i: i32, j: i32, k: i32) -> bool { *self.get(i, j, k) & TYPE_EMPTY != 0 }
    pub fn is_empty_pos(&self, p: Vec3i) -> bool { self.is_empty_cell(p.x, p.y, p.z) }
    pub fn is_empty_at(&self, p: Vec3) -> bool { self.get_at(p) & TYPE_EMPTY != 0 }
    pub fn is_outflow_idx(&self, idx: IndexInt) -> bool { self.get_idx(idx) & TYPE_OUTFLOW != 0 }
    pub fn is_outflow(&self, i: i32, j: i32, k: i32) -> bool { *self.get(i, j, k) & TYPE_OUTFLOW != 0 }
    pub fn is_outflow_pos(&self, p: Vec3i) -> bool { self.is_outflow(p.x, p.y, p.z) }
    pub fn is_outflow_at(&self, p: Vec3) -> bool { self.get_at(p) & TYPE_OUTFLOW != 0 }
    pub fn is_open_idx(&self, idx: IndexInt) -> bool { self.get_idx(idx) & TYPE_OPEN != 0 }
    pub fn is_open(&self, i: i32, j: i32, k: i32) -> bool { *self.get(i, j, k) & TYPE_OPEN != 0 }
    pub fn is_open_pos(&self, p: Vec3i) -> bool { self.is_open(p.x, p.y, p.z) }
    pub fn is_open_at(&self, p: Vec3) -> bool { self.get_at(p) & TYPE_OPEN != 0 }
    pub fn is_stick_idx(&self, idx: IndexInt) -> bool { self.get_idx(idx) & TYPE_STICK != 0 }
    pub fn is_stick(&self, i: i32, j: i32, k: i32) -> bool { *self.get(i, j, k) & TYPE_STICK != 0 }
    pub fn is_stick_pos(&self, p: Vec3i) -> bool { self.is_stick(p.x, p.y, p.z) }
    pub fn is_stick_at(&self, p: Vec3) -> bool { self.get_at(p) & TYPE_STICK != 0 }

    /// Upstream InitMinXWall(w, phiWalls): phi = min(i-w-0.5, phi).
    pub fn init_min_x_wall(&self, w: i32, phi: &mut Grid<Real>) {
        for (i, j, k) in kernel::for_ijk(phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d()) {
            let v = (i as Real - w as Real - 0.5).min(*phi.get(i, j, k)); phi.set(i, j, k, v);
        }
    }
    /// Upstream InitMaxXWall: phi = min(sx-i-1.5-w, phi).
    pub fn init_max_x_wall(&self, w: i32, phi: &mut Grid<Real>) {
        let sx = self.get_size_x();
        for (i, j, k) in kernel::for_ijk(phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d()) {
            let v = (sx as Real - i as Real - 1.5 - w as Real).min(*phi.get(i, j, k)); phi.set(i, j, k, v);
        }
    }
    pub fn init_min_y_wall(&self, w: i32, phi: &mut Grid<Real>) {
        for (i, j, k) in kernel::for_ijk(phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d()) {
            let v = (j as Real - w as Real - 0.5).min(*phi.get(i, j, k)); phi.set(i, j, k, v);
        }
    }
    pub fn init_max_y_wall(&self, w: i32, phi: &mut Grid<Real>) {
        let sy = self.get_size_y();
        for (i, j, k) in kernel::for_ijk(phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d()) {
            let v = (sy as Real - j as Real - 1.5 - w as Real).min(*phi.get(i, j, k)); phi.set(i, j, k, v);
        }
    }
    pub fn init_min_z_wall(&self, w: i32, phi: &mut Grid<Real>) {
        for (i, j, k) in kernel::for_ijk(phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d()) {
            let v = (k as Real - w as Real - 0.5).min(*phi.get(i, j, k)); phi.set(i, j, k, v);
        }
    }
    pub fn init_max_z_wall(&self, w: i32, phi: &mut Grid<Real>) {
        let sz = self.get_size_z();
        for (i, j, k) in kernel::for_ijk(phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d()) {
            let v = (sz as Real - k as Real - 1.5 - w as Real).min(*phi.get(i, j, k)); phi.set(i, j, k, v);
        }
    }

    /// Upstream initDomain(boundaryWidth, wall="xXyYzZ", open/inflow/outflow, phiWalls).
    /// Per direction scan order upstream: open > inflow > outflow > wall.
    pub fn init_domain(&mut self, w: i32, wall_in: &str, open_in: &str, inflow_in: &str, outflow_in: &str, phi_walls: Option<&mut Grid<Real>>) {
        let pad = |s: &str| { let mut v: Vec<char> = s.chars().collect(); v.extend(std::iter::repeat(' ').take(6)); v };
        let (wall, open, inflow, outflow) = (pad(wall_in), pad(open_in), pad(inflow_in), pad(outflow_in));
        let mut types = [0i32; 6];
        let mut set = [false; 6];
        let mut phi = phi_walls;
        if let Some(p) = phi.as_deref_mut() { p.set_const(1_000_000_000.0); }
        let dirs: [(usize, char); 6] = [(0, 'x'), (1, 'X'), (2, 'y'), (3, 'Y'), (4, 'z'), (5, 'Z')];
        for i in 0..6 {
            for (d, c) in dirs.iter().copied() {
                if d >= 4 && !self.is_3d() { continue; }
                if set[d] { continue; }
                if open[i] == c { types[d] = TYPE_OPEN; set[d] = true; }
                else if inflow[i] == c { types[d] = TYPE_INFLOW; set[d] = true; }
                else if outflow[i] == c { types[d] = TYPE_OUTFLOW; set[d] = true; }
                else if wall[i] == c {
                    types[d] = TYPE_OBSTACLE; set[d] = true;
                    if let Some(p) = phi.as_deref_mut() {
                        match d {
                            0 => self.init_min_x_wall(w, p),
                            1 => self.init_max_x_wall(w, p),
                            2 => self.init_min_y_wall(w, p),
                            3 => self.init_max_y_wall(w, p),
                            4 => self.init_min_z_wall(w, p),
                            _ => self.init_max_z_wall(w, p),
                        }
                    }
                }
            }
        }
        self.set_const(TYPE_EMPTY);
        self.init_boundaries(w, &types);
    }

    /// Upstream initBoundaries(w, types[6]) (sequential overwrites x-,x+,y-,y+,z-,z+).
    pub fn init_boundaries(&mut self, w: i32, types: &[i32; 6]) {
        let (sx, sy, sz) = (self.get_size_x(), self.get_size_y(), self.get_size_z());
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, self.is_3d()) {
            let idx = self.base.index(i, j, k) as usize;
            if i <= w { self.data[idx] = types[0]; }
            if i >= sx - 1 - w { self.data[idx] = types[1]; }
            if j <= w { self.data[idx] = types[2]; }
            if j >= sy - 1 - w { self.data[idx] = types[3]; }
            if self.is_3d() {
                if k <= w { self.data[idx] = types[4]; }
                if k >= sz - 1 - w { self.data[idx] = types[5]; }
            }
        }
    }

    /// Upstream fillGrid(type=TypeFluid).
    pub fn fill_grid(&mut self, ty: i32) {
        for c in self.data.iter_mut() {
            if *c & TYPE_OBSTACLE == 0 && *c & TYPE_INFLOW == 0 && *c & TYPE_OUTFLOW == 0 && *c & TYPE_OPEN == 0 {
                *c = (*c & !(TYPE_EMPTY | TYPE_FLUID)) | ty;
            }
        }
    }

    /// Upstream countCells(flag, bnd=0, mask=NULL): counts cells with any
    /// flag bit set; optional Real mask (1.0 where matched, else 0.0).
    pub fn count_cells(&self, flag: i32, bnd: i32, mask: Option<&mut Grid<Real>>) -> i32 {
        let mut cnt = 0i32;
        let mut mask = mask;
        for (i, j, k) in kernel::for_ijk(self.get_size_x(), self.get_size_y(), self.get_size_z(), self.is_3d()) {
            if let Some(m) = mask.as_deref_mut() { m.set(i, j, k, 0.0); }
            if bnd > 0 && !self.is_in_bounds_bnd(Vec3i::new(i, j, k), bnd) { continue; }
            if *self.get(i, j, k) & flag != 0 {
                cnt += 1;
                if let Some(m) = mask.as_deref_mut() { m.set(i, j, k, 1.0); }
            }
        }
        cnt
    }
}

/// Upstream isIsolatedFluidCell(idx, flags) (border cells walk out of
/// bounds upstream; checked indexing panics here instead of C++ UB).
pub fn is_isolated_fluid_cell(idx: IndexInt, flags: &FlagGrid) -> bool {
    if !flags.is_fluid_idx(idx) { return false; }
    if flags.is_fluid_idx(idx - flags.get_stride_x()) { return false; }
    if flags.is_fluid_idx(idx + flags.get_stride_x()) { return false; }
    if flags.is_fluid_idx(idx - flags.get_stride_y()) { return false; }
    if flags.is_fluid_idx(idx + flags.get_stride_y()) { return false; }
    if !flags.is_3d() { return true; }
    if flags.is_fluid_idx(idx - flags.get_stride_z()) { return false; }
    if flags.is_fluid_idx(idx + flags.get_stride_z()) { return false; }
    true
}

/// Upstream markIsolatedFluidCell(flags, mark).
pub fn mark_isolated_fluid_cell(flags: &mut FlagGrid, mark: i32) {
    let n = flags.len();
    for idx in 0..n as IndexInt {
        if is_isolated_fluid_cell(idx, flags) { flags.data_mut()[idx as usize] = mark; }
    }
}

/// Upstream getGridAvg(source, flags=NULL): mean over fluid cells if flags
/// given, else all cells; -1 when there are no cells (upstream).
pub fn get_grid_avg(source: &Grid<Real>, flags: Option<&FlagGrid>) -> Real {
    let mut sum = 0f64;
    let mut cells = 0f64;
    match flags {
        Some(f) => {
            for (v, fl) in source.data().iter().zip(f.data().iter()) {
                if *fl & TYPE_FLUID != 0 { sum += *v as f64; cells += 1.0; }
            }
        }
        None => {
            for v in source.data().iter() { sum += *v as f64; cells += 1.0; }
        }
    }
    if cells > 0.0 { (sum / cells) as Real } else { -1.0 }
}

/// Upstream copyMACData(source, target, flags, flag, bnd) (grid.cpp).
pub fn copy_mac_data(source: &Grid<Vec3>, target: &mut Grid<Vec3>, flags: &FlagGrid, flag: i32, bnd: i32) -> Result<(), Error> {
    if source.get_size() != target.get_size() {
        return Err(Error::new(format!("different grid resolutions {} vs {}", source.get_size(), target.get_size())));
    }
    for (i, j, k) in kernel::for_ijk_bnd(target.get_size_x(), target.get_size_y(), target.get_size_z(), target.is_3d(), bnd) {
        if *flags.get(i, j, k) & flag != 0 {
            let v = *source.get(i, j, k);
            target.set(i, j, k, v);
        }
    }
    Ok(())
}

#[cfg(test)]
mod flag_tests {
    use super::*;
    #[test] fn predicates() {
        let mut g = Grid::flag_new(Vec3i::new(3, 3, 3), true);
        assert_eq!(g.get_grid_type(), 34);
        g.set(1, 1, 1, TYPE_FLUID | TYPE_STICK);
        g.set(0, 0, 0, TYPE_OBSTACLE);
        assert!(g.is_fluid(1, 1, 1)); assert!(g.is_stick_pos(Vec3i::new(1, 1, 1))); assert!(g.is_fluid_at(Vec3::new(1.9, 1.0, 1.0)));
        assert!(g.is_obstacle_idx(0)); assert!(!g.is_empty_cell(1, 1, 1));
        assert_eq!(g.get_at(Vec3::new(1.9, 1.9, 1.9)), TYPE_FLUID | TYPE_STICK);
    }
    #[test] fn init_domain_walls_and_phi() {
        let mut g = Grid::flag_new(Vec3i::new(5, 5, 5), true);
        let mut phi = RealGrid::new(Vec3i::new(5, 5, 5), true);
        g.init_domain(1, "xXyYzZ", "", "", "", Some(&mut phi));
        assert!(g.is_obstacle(0, 2, 2)); assert!(g.is_obstacle(4, 2, 2)); assert!(g.is_obstacle(2, 2, 4));
        assert!(g.is_obstacle(2, 2, 3)); // 3 >= 5-1-1 -> z-max boundary
        assert!(!g.is_obstacle(2, 2, 2));
        assert!((phi[(2, 2, 2)] - 0.5).abs() < 1e-6, "{}", phi[(2, 2, 2)]);
        let mut g2 = Grid::flag_new(Vec3i::new(5, 5, 5), true);
        g2.init_domain(0, "XyYzZ", "x", "", "", None);
        assert!(g2.is_open(0, 2, 2)); assert!(g2.is_obstacle(4, 2, 2)); assert!(g2.is_empty_cell(2, 2, 2));
    }
    #[test] fn fill_and_count() {
        let mut g = Grid::flag_new(Vec3i::new(4, 4, 4), true);
        g.set_const(TYPE_EMPTY);
        g.set(0, 0, 0, TYPE_OBSTACLE);
        g.set(1, 0, 0, TYPE_INFLOW);
        g.fill_grid(TYPE_FLUID);
        assert_eq!(g[(0, 0, 0)], TYPE_OBSTACLE);
        assert_eq!(g[(1, 0, 0)], TYPE_INFLOW);
        assert_eq!(g[(2, 2, 2)], TYPE_FLUID);
        let mut mask = RealGrid::new(Vec3i::new(4, 4, 4), true);
        let n = g.count_cells(TYPE_FLUID, 0, Some(&mut mask));
        assert_eq!(n, 62);
        assert_eq!(mask[(2, 2, 2)], 1.0); assert_eq!(mask[(0, 0, 0)], 0.0);
        let n1 = g.count_cells(TYPE_FLUID, 1, None);
        assert_eq!(n1, 8);
    }
    #[test] fn isolated_and_avg() {
        let mut g = Grid::flag_new(Vec3i::new(5, 5, 5), true);
        g.set_const(TYPE_EMPTY);
        let c = g.base.index(2, 2, 2);
        g.data_mut()[c as usize] = TYPE_FLUID;
        assert!(is_isolated_fluid_cell(c, &g));
        let c2 = g.base.index(3, 2, 2); g.data_mut()[c2 as usize] = TYPE_FLUID;
        assert!(!is_isolated_fluid_cell(c, &g));
        let mut src = RealGrid::new(Vec3i::new(5, 5, 5), true);
        src.set_const(4.0);
        assert_eq!(get_grid_avg(&src, None), 4.0);
        assert_eq!(get_grid_avg(&src, Some(&g)), 4.0);
        let none = Grid::flag_new(Vec3i::new(5, 5, 5), true);
        assert_eq!(get_grid_avg(&src, Some(&none)), -1.0);
        let mut m = Grid::flag_new(Vec3i::new(5, 5, 5), true);
        m.set_const(TYPE_EMPTY); m.data_mut()[c as usize] = TYPE_FLUID;
        mark_isolated_fluid_cell(&mut m, 77);
        assert_eq!(m.data()[c as usize], 77);
    }
    #[test] fn copy_mac_data_filter() {
        let mut flags = Grid::flag_new(Vec3i::new(3, 3, 3), true);
        flags.set_const(0); flags.set(1, 1, 1, TYPE_FLUID);
        let mut src2 = Grid::mac_new(Vec3i::new(3, 3, 3), true);
        src2.set_const(Vec3::new(5.0, 5.0, 5.0));
        let mut tgt = Grid::mac_new(Vec3i::new(3, 3, 3), true);
        copy_mac_data(&src2, &mut tgt, &flags, TYPE_FLUID, 0).unwrap();
        assert_eq!(tgt[(1, 1, 1)], Vec3::new(5.0, 5.0, 5.0));
        assert_eq!(tgt[(0, 0, 0)], Vec3::ZERO);
        let bad = Grid::mac_new(Vec3i::new(2, 2, 2), true);
        assert!(copy_mac_data(&bad, &mut tgt, &flags, TYPE_FLUID, 0).is_err());
    }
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