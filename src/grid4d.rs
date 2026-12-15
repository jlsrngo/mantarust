//! Port of upstream source/grid4d.h + grid4d.cpp.
//! Upstream sizes/dx come from a 3D FluidSolver with fourthDim>0
//! (assert "To use 4d grids create a 3d solver with fourthDim>0");
//! here size is a constructor parameter and that assert is not enforced.
//! dx ignores the t dimension upstream (loop c<3) — kept.
//! Deferred: save/load (fileio step), printGrid (gui/debug step).

use crate::general::{clamp as scalar_clamp, Error, IndexInt, SafeDivide};
use crate::grid::Grid;
use crate::interpol::InterpCell;
use crate::kernel;
use crate::vector4d::{clamp_vec4, interpol4d, norm_square4, Vec4, Vec4i};
use crate::vectorbase::{clamp_vec3, norm_square, Real, Vec3, Vec3i};
use std::ops::{AddAssign, Deref, DerefMut, Index, IndexMut, Mul, MulAssign, SubAssign};

/// Upstream Grid4dBase::Grid4dType.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Grid4dType { TypeNone = 0, TypeReal = 1, TypeInt = 2, TypeVec3 = 4, TypeVec4 = 8 }
impl Grid4dType { pub const fn as_i32(self) -> i32 { self as i32 } }

/// Upstream class Grid4dBase (without FluidSolver/PbClass parent).
#[derive(Debug, Clone, PartialEq)]
pub struct Grid4dBase {
    m_type: i32,
    m_size: Vec4i,
    m_dx: Real,
    m_stride_z: IndexInt,
    m_stride_t: IndexInt,
    pub name: String,
}
impl Grid4dBase {
    /// Mirrors Grid4d construction: strideZ=sx*sy, strideT=strideZ*sz,
    /// dx = 1/max(sx,sy,sz) (t ignored).
    pub fn new(size: Vec4i) -> Self {
        let m_stride_z = size.x as IndexInt * size.y as IndexInt;
        let m_stride_t = m_stride_z * size.z as IndexInt;
        let sizemax = size.x.max(size.y).max(size.z);
        Self { m_type: Grid4dType::TypeNone.as_i32(), m_dx: 1.0 / sizemax as Real, m_stride_z, m_stride_t, m_size: size, name: String::new() }
    }
    pub fn set_type(&mut self, t: i32) { self.m_type = t; }
    pub fn get_size_x(&self) -> i32 { self.m_size.x }
    pub fn get_size_y(&self) -> i32 { self.m_size.y }
    pub fn get_size_z(&self) -> i32 { self.m_size.z }
    pub fn get_size_t(&self) -> i32 { self.m_size.t }
    pub fn get_size(&self) -> Vec4i { self.m_size }
    pub fn get_stride_x(&self) -> IndexInt { 1 }
    pub fn get_stride_y(&self) -> IndexInt { self.m_size.x as IndexInt }
    pub fn get_stride_z(&self) -> IndexInt { self.m_stride_z }
    pub fn get_stride_t(&self) -> IndexInt { self.m_stride_t }
    pub fn get_dx(&self) -> Real { self.m_dx }
    pub fn get_type(&self) -> i32 { self.m_type }
    pub fn is_3d(&self) -> bool { true }
    pub fn is_4d(&self) -> bool { true }
    pub fn check_index(&self, i: i32, j: i32, k: i32, t: i32) -> Result<(), Error> {
        if i < 0 || j < 0 || i >= self.m_size.x || j >= self.m_size.y || k < 0 || k >= self.m_size.z || t < 0 || t >= self.m_size.t {
            return Err(Error::new(format!("Grid4d {} dim {} : index {},{},{},{} out of bound ", self.name, self.m_size, i, j, k, t)));
        }
        Ok(())
    }
    pub fn check_index_flat(&self, idx: IndexInt) -> Result<(), Error> {
        let total = self.m_size.x as IndexInt * self.m_size.y as IndexInt * self.m_size.z as IndexInt * self.m_size.t as IndexInt;
        if idx < 0 || idx >= total {
            return Err(Error::new(format!("Grid4d {} dim {} : index {} out of bound ", self.name, self.m_size, idx)));
        }
        Ok(())
    }
    pub fn is_in_bounds(&self, p: Vec4i) -> bool {
        p.x >= 0 && p.y >= 0 && p.z >= 0 && p.t >= 0 && p.x < self.m_size.x && p.y < self.m_size.y && p.z < self.m_size.z && p.t < self.m_size.t
    }
    pub fn is_in_bounds_bnd(&self, p: Vec4i, bnd: i32) -> bool {
        p.x >= bnd && p.y >= bnd && p.x < self.m_size.x - bnd && p.y < self.m_size.y - bnd
            && p.z >= bnd && p.z < self.m_size.z - bnd && p.t >= bnd && p.t < self.m_size.t - bnd
    }
    pub fn is_in_bounds_vec4(&self, p: Vec4, bnd: i32) -> bool {
        self.is_in_bounds_bnd(Vec4i::new(p.x as i32, p.y as i32, p.z as i32, p.t as i32), bnd)
    }
    pub fn is_in_bounds_idx(&self, idx: IndexInt) -> bool {
        let total = self.m_size.x as IndexInt * self.m_size.y as IndexInt * self.m_size.z as IndexInt * self.m_size.t as IndexInt;
        idx >= 0 && idx < total
    }
    pub fn is_in_bounds_tt(&self, i: i32, j: i32, k: i32, t: i32, bnd: i32) -> bool {
        self.is_in_bounds_bnd(Vec4i::new(i, j, k, t), bnd)
    }
    pub fn index(&self, i: i32, j: i32, k: i32, t: i32) -> IndexInt {
        i as IndexInt + self.m_size.x as IndexInt * j as IndexInt + self.m_stride_z * k as IndexInt + self.m_stride_t * t as IndexInt
    }
    pub fn index_pos(&self, p: Vec4i) -> IndexInt { self.index(p.x, p.y, p.z, p.t) }
}

/// Upstream calcGridSizeFactor4d(Vec4i, Vec4i).
pub fn calc_grid_size_factor4d(s1: Vec4i, s2: Vec4i) -> Vec4 {
    Vec4::new(s1.x as Real / s2.x as Real, s1.y as Real / s2.y as Real, s1.z as Real / s2.z as Real, s1.t as Real / s2.t as Real)
}
/// Upstream calcGridSizeFactor4d(Vec4, Vec4).
pub fn calc_grid_size_factor4d_f(s1: Vec4, s2: Vec4) -> Vec4 {
    Vec4::new(s1.x / s2.x, s1.y / s2.y, s1.z / s2.z, s1.t / s2.t)
}

/// Upstream typeList<T>() for 4d grids.
pub trait Grid4dCellType { const GRID4D_TYPE: i32; }
impl Grid4dCellType for Real { const GRID4D_TYPE: i32 = Grid4dType::TypeReal.as_i32(); }
impl Grid4dCellType for i32 { const GRID4D_TYPE: i32 = Grid4dType::TypeInt.as_i32(); }
impl Grid4dCellType for Vec3 { const GRID4D_TYPE: i32 = Grid4dType::TypeVec3.as_i32(); }
impl Grid4dCellType for Vec4 { const GRID4D_TYPE: i32 = Grid4dType::TypeVec4.as_i32(); }

/// Upstream template<class T> class Grid4d : public Grid4dBase.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid4d<T> { base: Grid4dBase, data: Vec<T> }
impl<T> Deref for Grid4d<T> { type Target = Grid4dBase; fn deref(&self) -> &Grid4dBase { &self.base } }
impl<T> DerefMut for Grid4d<T> { fn deref_mut(&mut self) -> &mut Grid4dBase { &mut self.base } }

impl<T: Clone + Default + Grid4dCellType> Grid4d<T> {
    /// Upstream Grid4d(parent, show): zero-filled, type = typeList<T>().
    pub fn new(size: Vec4i) -> Self {
        let n = total_cells4(size);
        let mut g = Self { base: Grid4dBase::new(size), data: vec![T::default(); n] };
        g.base.set_type(T::GRID4D_TYPE);
        g
    }
}
impl<T> Grid4d<T> {
    pub fn from_vec(size: Vec4i, data: Vec<T>) -> Self {
        assert_eq!(data.len(), total_cells4(size), "Grid4d::from_vec size mismatch");
        Self { base: Grid4dBase::new(size), data }
    }
    pub fn base(&self) -> &Grid4dBase { &self.base }
    pub fn base_mut(&mut self) -> &mut Grid4dBase { &mut self.base }
    pub fn data(&self) -> &[T] { &self.data }
    pub fn data_mut(&mut self) -> &mut Vec<T> { &mut self.data }
    pub fn len(&self) -> usize { self.data.len() }
    pub fn is_empty(&self) -> bool { self.data.is_empty() }
    pub fn get(&self, i: i32, j: i32, k: i32, t: i32) -> &T { &self.data[self.base.index(i, j, k, t) as usize] }
    pub fn get_mut(&mut self, i: i32, j: i32, k: i32, t: i32) -> &mut T { let idx = self.base.index(i, j, k, t) as usize; &mut self.data[idx] }
    pub fn get_idx(&self, idx: IndexInt) -> &T { &self.data[idx as usize] }
    pub fn get_idx_mut(&mut self, idx: IndexInt) -> &mut T { &mut self.data[idx as usize] }
    pub fn get_pos(&self, p: Vec4i) -> &T { self.get(p.x, p.y, p.z, p.t) }
    pub fn set(&mut self, i: i32, j: i32, k: i32, t: i32, v: T) { *self.get_mut(i, j, k, t) = v; }
    pub fn get_grid_type(&self) -> i32 { self.base.get_type() }
    pub fn swap(&mut self, other: &mut Grid4d<T>) -> Result<(), Error> {
        if other.get_size() != self.get_size() {
            return Err(Error::new("Grid4d::swap(): Grid4d dimensions mismatch."));
        }
        std::mem::swap(&mut self.data, &mut other.data);
        Ok(())
    }
}
impl<T: Clone + Default> Grid4d<T> {
    pub fn clear(&mut self) { self.data.fill(T::default()); }
    pub fn set_const(&mut self, v: T) { self.data.fill(v); }
    /// Upstream copyFrom ("different Grid4d resolutions ..." on mismatch).
    pub fn copy_from(&mut self, a: &Grid4d<T>, copy_type: bool) -> Result<(), Error> {
        if a.get_size() != self.get_size() {
            return Err(Error::new(format!("different Grid4d resolutions {} vs {}", a.get_size(), self.get_size())));
        }
        self.data.clone_from(&a.data);
        if copy_type { self.base.set_type(a.get_type()); }
        Ok(())
    }
}
impl<T: Clone + AddAssign<T>> Grid4d<T> {
    pub fn add_const(&mut self, v: T) { for c in self.data.iter_mut() { *c += v.clone(); } }
    pub fn add(&mut self, a: &Grid4d<T>) { assert_eq!(a.len(), self.len()); for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c += o.clone(); } }
}
impl<T: Clone + SubAssign<T>> Grid4d<T> {
    pub fn sub(&mut self, a: &Grid4d<T>) { assert_eq!(a.len(), self.len()); for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c -= o.clone(); } }
}
impl<T: Clone + MulAssign<T>> Grid4d<T> {
    pub fn mult_const(&mut self, v: T) { for c in self.data.iter_mut() { *c *= v.clone(); } }
    pub fn mult(&mut self, a: &Grid4d<T>) { assert_eq!(a.len(), self.len()); for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c *= o.clone(); } }
}
impl<T: Clone + AddAssign<T>> Grid4d<T> where T: Mul<Output = T> {
    pub fn add_scaled(&mut self, a: &Grid4d<T>, factor: T) { assert_eq!(a.len(), self.len()); for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c += factor.clone() * o.clone(); } }
}
impl<T: Clone + SafeDivide> Grid4d<T> {
    /// Upstream safeDivide (Grid4dSafeDiv).
    pub fn safe_divide(&mut self, a: &Grid4d<T>) {
        assert_eq!(a.len(), self.len());
        for (c, o) in self.data.iter_mut().zip(a.data.iter()) { *c = (*c).safe_divide(*o); }
    }
}
impl<T: Clone + InterpCell> Grid4d<T> {
    /// Upstream getInterpolated(pos) (interpol4d).
    pub fn get_interpolated(&self, pos: Vec4) -> T {
        interpol4d(self.data(), self.get_size(), self.get_stride_z(), self.get_stride_t(), pos)
    }
}
impl<T: Clone> Grid4d<T> {
    /// Upstream setBound(value, boundaryWidth) (knSetBnd4d, all 4 faces).
    pub fn set_bound(&mut self, value: T, w: i32) {
        let (sx, sy, sz, st) = (self.get_size_x(), self.get_size_y(), self.get_size_z(), self.get_size_t());
        for (i, j, k, t) in kernel::for_ijkt_bnd(sx, sy, sz, st, true, true, 0) {
            if i <= w || i >= sx - 1 - w || j <= w || j >= sy - 1 - w || k <= w || k >= sz - 1 - w || t <= w || t >= st - 1 - w {
                self.set(i, j, k, t, value.clone());
            }
        }
    }
    /// Upstream setBoundNeumann(boundaryWidth) (knSetBnd4dNeumann, sequential t/k/j/i).
    pub fn set_bound_neumann(&mut self, w: i32) {
        let (sx, sy, sz, st) = (self.get_size_x(), self.get_size_y(), self.get_size_z(), self.get_size_t());
        for (i, j, k, t) in kernel::for_ijkt_bnd(sx, sy, sz, st, true, true, 0) {
            let (mut si, mut sj, mut sk, mut sst, mut set) = (i, j, k, t, false);
            if i <= w { si = w + 1; set = true; }
            if i >= sx - 1 - w { si = sx - 1 - w - 1; set = true; }
            if j <= w { sj = w + 1; set = true; }
            if j >= sy - 1 - w { sj = sy - 1 - w - 1; set = true; }
            if k <= w { sk = w + 1; set = true; }
            if k >= sz - 1 - w { sk = sz - 1 - w - 1; set = true; }
            if t <= w { sst = w + 1; set = true; }
            if t >= st - 1 - w { sst = st - 1 - w - 1; set = true; }
            if set { let v = self.get(si, sj, sk, sst).clone(); self.set(i, j, k, t, v); }
        }
    }
}
impl Grid4d<Real> {
    pub fn clamp(&mut self, min: Real, max: Real) { for c in self.data.iter_mut() { *c = scalar_clamp(*c, min, max); } }
    pub fn get_max(&self) -> Real { self.data.iter().copied().fold(-f32::MAX, f32::max) }
    pub fn get_min(&self) -> Real { self.data.iter().copied().fold(f32::MAX, f32::min) }
    pub fn get_max_abs(&self) -> Real { self.get_min().abs().max(self.get_max().abs()) }
}
impl Grid4d<i32> {
    pub fn clamp(&mut self, min: Real, max: Real) { for c in self.data.iter_mut() { *c = scalar_clamp(*c, min as i32, max as i32); } }
    pub fn get_max(&self) -> Real { self.data.iter().copied().fold(i32::MIN, i32::max) as Real }
    pub fn get_min(&self) -> Real { self.data.iter().copied().fold(i32::MAX, i32::min) as Real }
    pub fn get_max_abs(&self) -> Real { self.get_min().abs().max(self.get_max().abs()) }
}
impl Grid4d<Vec3> {
    pub fn clamp(&mut self, min: Real, max: Real) { for c in self.data.iter_mut() { *c = clamp_vec3(*c, Vec3::splat(min), Vec3::splat(max)); } }
    pub fn get_max(&self) -> Real { self.data.iter().map(|v| norm_square(*v)).fold(-f32::MAX, f32::max).sqrt() }
    pub fn get_min(&self) -> Real { self.data.iter().map(|v| norm_square(*v)).fold(f32::MAX, f32::min).sqrt() }
    pub fn get_max_abs(&self) -> Real { self.get_max() }
}
impl Grid4d<Vec4> {
    pub fn clamp(&mut self, min: Real, max: Real) { for c in self.data.iter_mut() { *c = clamp_vec4(*c, Vec4::splat(min), Vec4::splat(max)); } }
    pub fn get_max(&self) -> Real { self.data.iter().map(|v| norm_square4(*v)).fold(-f32::MAX, f32::max).sqrt() }
    pub fn get_min(&self) -> Real { self.data.iter().map(|v| norm_square4(*v)).fold(f32::MAX, f32::min).sqrt() }
    pub fn get_max_abs(&self) -> Real { self.get_max() }
}

impl<T> Index<usize> for Grid4d<T> { type Output = T; fn index(&self, i: usize) -> &T { &self.data[i] } }
impl<T> IndexMut<usize> for Grid4d<T> { fn index_mut(&mut self, i: usize) -> &mut T { &mut self.data[i] } }
impl<T> Index<(i32, i32, i32, i32)> for Grid4d<T> { type Output = T; fn index(&self, ijkt: (i32, i32, i32, i32)) -> &T { self.get(ijkt.0, ijkt.1, ijkt.2, ijkt.3) } }
impl<T> IndexMut<(i32, i32, i32, i32)> for Grid4d<T> { fn index_mut(&mut self, ijkt: (i32, i32, i32, i32)) -> &mut T { self.get_mut(ijkt.0, ijkt.1, ijkt.2, ijkt.3) } }

fn total_cells4(size: Vec4i) -> usize {
    (size.x.max(0) as usize).checked_mul(size.y.max(0) as usize)
        .and_then(|n| n.checked_mul(size.z.max(0) as usize))
        .and_then(|n| n.checked_mul(size.t.max(0) as usize))
        .expect("grid4d size overflow")
}

/// Upstream PYTHON aliases.
pub type Grid4Int = Grid4d<i32>;
pub type Grid4Real = Grid4d<Real>;
pub type Grid4Vec3 = Grid4d<Vec3>;
pub type Grid4Vec4 = Grid4d<Vec4>;

/// Upstream getGradient4d (index clamped to [1, size-2] per axis).
pub fn get_gradient4d(data: &Grid4d<Real>, i0: i32, j0: i32, k0: i32, t0: i32) -> Vec4 {
    let cl = |v: i32, sz: i32| v.min(sz - 2).max(1);
    let (i, j, k, t) = (cl(i0, data.get_size_x()), cl(j0, data.get_size_y()), cl(k0, data.get_size_z()), cl(t0, data.get_size_t()));
    Vec4::new(
        data.get(i + 1, j, k, t) - data.get(i - 1, j, k, t),
        data.get(i, j + 1, k, t) - data.get(i, j - 1, k, t),
        data.get(i, j, k + 1, t) - data.get(i, j, k - 1, t),
        data.get(i, j, k, t + 1) - data.get(i, j, k, t - 1))
}

/// Upstream getComponent4d (knGetComp4d).
pub fn get_component4d(src: &Grid4d<Vec4>, dst: &mut Grid4d<Real>, c: usize) {
    for idx in 0..src.len() { dst.data_mut()[idx] = src.data()[idx][c]; }
}
/// Upstream setComponent4d (knSetComp4d).
pub fn set_component4d(src: &Grid4d<Real>, dst: &mut Grid4d<Vec4>, c: usize) {
    for idx in 0..src.len() { dst.data_mut()[idx][c] = src.data()[idx]; }
}
/// Upstream grid4dMaxDiff.
pub fn grid4d_max_diff(g1: &Grid4d<Real>, g2: &Grid4d<Real>) -> Real {
    let mut m = 0f64;
    for (i, j, k, t) in kernel::for_ijkt_bnd(g1.get_size_x(), g1.get_size_y(), g1.get_size_z(), g1.get_size_t(), true, true, 0) {
        m = m.max((*g1.get(i, j, k, t) - *g2.get(i, j, k, t)).abs() as f64);
    }
    m as Real
}
/// Upstream grid4dMaxDiffInt.
pub fn grid4d_max_diff_int(g1: &Grid4d<i32>, g2: &Grid4d<i32>) -> Real {
    let mut m = 0f64;
    for (i, j, k, t) in kernel::for_ijkt_bnd(g1.get_size_x(), g1.get_size_y(), g1.get_size_z(), g1.get_size_t(), true, true, 0) {
        m = m.max((*g1.get(i, j, k, t) as f64 - *g2.get(i, j, k, t) as f64).abs());
    }
    m as Real
}
/// Upstream grid4dMaxDiffVec3.
pub fn grid4d_max_diff_vec3(g1: &Grid4d<Vec3>, g2: &Grid4d<Vec3>) -> Real {
    let mut m = 0f64;
    for (i, j, k, t) in kernel::for_ijkt_bnd(g1.get_size_x(), g1.get_size_y(), g1.get_size_z(), g1.get_size_t(), true, true, 0) {
        let (a, b) = (g1.get(i, j, k, t), g2.get(i, j, k, t));
        m = m.max((a.x as f64 - b.x as f64).abs() + (a.y as f64 - b.y as f64).abs() + (a.z as f64 - b.z as f64).abs());
    }
    m as Real
}
/// Upstream grid4dMaxDiffVec4.
pub fn grid4d_max_diff_vec4(g1: &Grid4d<Vec4>, g2: &Grid4d<Vec4>) -> Real {
    let mut m = 0f64;
    for (i, j, k, t) in kernel::for_ijkt_bnd(g1.get_size_x(), g1.get_size_y(), g1.get_size_z(), g1.get_size_t(), true, true, 0) {
        let (a, b) = (g1.get(i, j, k, t), g2.get(i, j, k, t));
        m = m.max((a.x as f64 - b.x as f64).abs() + (a.y as f64 - b.y as f64).abs() + (a.z as f64 - b.z as f64).abs() + (a.t as f64 - b.t as f64).abs());
    }
    m as Real
}
/// Upstream setRegion4d / setRegion4dVec4 (knSetRegion4d, inclusive bounds).
pub fn set_region4d<T: Clone>(dst: &mut Grid4d<T>, start: Vec4, end: Vec4, value: T) {
    for (i, j, k, t) in kernel::for_ijkt_bnd(dst.get_size_x(), dst.get_size_y(), dst.get_size_z(), dst.get_size_t(), true, true, 0) {
        let p = [i as Real, j as Real, k as Real, t as Real];
        let (s, e) = (start.to_array(), end.to_array());
        if (0..4).all(|c| p[c] >= s[c] && p[c] <= e[c]) { dst.set(i, j, k, t, value.clone()); }
    }
}
/// Upstream getSliceFrom4d.
pub fn get_slice_from4d(src: &Grid4d<Real>, srct: i32, dst: &mut Grid<Real>) {
    if !src.is_in_bounds(Vec4i::new(0, 0, 0, srct)) { return; }
    for k in 0..src.get_size_z() { for j in 0..src.get_size_y() { for i in 0..src.get_size_x() {
        if !dst.is_in_bounds(Vec3i::new(i, j, k)) { continue; }
        let v = *src.get(i, j, k, srct);
        dst.set(i, j, k, v);
    } } }
}
/// Upstream getSliceFrom4dVec (optional t-component grid).
pub fn get_slice_from4d_vec(src: &Grid4d<Vec4>, srct: i32, dst: &mut Grid<Vec3>, dstt: Option<&mut Grid<Real>>) {
    if !src.is_in_bounds(Vec4i::new(0, 0, 0, srct)) { return; }
    let mut dstt = dstt;
    for k in 0..src.get_size_z() { for j in 0..src.get_size_y() { for i in 0..src.get_size_x() {
        if !dst.is_in_bounds(Vec3i::new(i, j, k)) { continue; }
        let v = *src.get(i, j, k, srct);
        dst.set(i, j, k, Vec3::new(v.x, v.y, v.z));
        if let Some(tt) = dstt.as_deref_mut() { tt.set(i, j, k, v.t); }
    } } }
}
/// Upstream gridFactor4d (optional desired size per component).
pub fn grid_factor4d(s1: Vec4, s2_in: Vec4, opt_size: Vec4, scale: Vec4, offset: Vec4) -> (Vec4, Vec4) {
    let mut s2 = s2_in;
    for c in 0..4 { if opt_size[c] > 0.0 { s2[c] = opt_size[c]; } }
    let src_fac = calc_grid_size_factor4d_f(s1, s2) / scale;
    let ret_off = -offset * src_fac + src_fac * 0.5;
    (src_fac, ret_off)
}
fn interpolate_grid4d_impl<T: Clone + InterpCell>(target: &mut Grid4d<T>, source: &Grid4d<T>, offset: Vec4, scale: Vec4, size: Vec4) {
    let (src_fac, off2) = grid_factor4d(Vec4::from(source.get_size()), Vec4::from(target.get_size()), size, scale, offset);
    for (i, j, k, t) in kernel::for_ijkt_bnd(target.get_size_x(), target.get_size_y(), target.get_size_z(), target.get_size_t(), true, true, 0) {
        let pos = Vec4::new(i as Real, j as Real, k as Real, t as Real) * src_fac + off2;
        let v = source.get_interpolated(pos);
        target.set(i, j, k, t, v);
    }
}
/// Upstream interpolateGrid4d (Real; defaults offset 0, scale 1, size -1).
pub fn interpolate_grid4d(target: &mut Grid4d<Real>, source: &Grid4d<Real>, offset: Vec4, scale: Vec4, size: Vec4) {
    interpolate_grid4d_impl(target, source, offset, scale, size);
}
/// Upstream interpolateGrid4dVec (Vec4).
pub fn interpolate_grid4d_vec(target: &mut Grid4d<Vec4>, source: &Grid4d<Vec4>, offset: Vec4, scale: Vec4, size: Vec4) {
    interpolate_grid4d_impl(target, source, offset, scale, size);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn base_dims_index() {
        let g = Grid4dBase::new(Vec4i::new(4, 3, 2, 9));
        assert_eq!(g.get_stride_z(), 12); assert_eq!(g.get_stride_t(), 24);
        assert!((g.get_dx() - 0.25).abs() < 1e-6);
        assert!(g.is_3d() && g.is_4d());
        assert_eq!(g.index(1, 1, 1, 1), 41);
        assert!(!g.is_in_bounds_bnd(Vec4i::new(1, 1, 1, 1), 1)); // z range 1..1 empty for size_z=2
        assert!(Grid4dBase::new(Vec4i::new(4, 4, 4, 4)).is_in_bounds_bnd(Vec4i::new(1, 1, 1, 1), 1));
        assert!(!g.is_in_bounds_bnd(Vec4i::new(1, 1, 1, 8), 1));
        assert!(g.check_index(3, 2, 1, 8).is_ok());
        assert!(g.check_index(0, 0, 0, 9).is_err());
        let f = calc_grid_size_factor4d(Vec4i::new(10, 5, 4, 2), Vec4i::new(20, 5, 2, 2));
        assert_eq!(f, Vec4::new(0.5, 1.0, 2.0, 1.0));
    }
    #[test] fn storage_ops() {
        let mut g = Grid4Real::new(Vec4i::new(3, 3, 3, 2));
        assert_eq!(g.len(), 54);
        assert_eq!(g.get_grid_type(), 1);
        g.set(1, 1, 1, 1, 7.0);
        assert_eq!(g[(1, 1, 1, 1)], 7.0);
        assert_eq!(g[40], 7.0); // 1 + 3 + 9 + 27
        g.set_const(2.0);
        let mut a = Grid4Real::new(Vec4i::new(3, 3, 3, 2)); a.set_const(1.0);
        g.add(&a); assert_eq!(g[0], 3.0);
        g.sub(&a); assert_eq!(g[0], 2.0);
        g.mult(&a); assert_eq!(g[0], 2.0);
        g.add_scaled(&a, 3.0); assert_eq!(g[0], 5.0);
        g.clamp(0.0, 4.0); assert_eq!(g[0], 4.0);
        g.safe_divide(&a); assert_eq!(g[0], 4.0);
        assert_eq!(g.get_max(), 4.0); assert_eq!(g.get_min(), 4.0); assert_eq!(g.get_max_abs(), 4.0);
        let mut h = Grid4Real::new(Vec4i::new(3, 3, 3, 2));
        h.copy_from(&g, true).unwrap();
        assert_eq!(h.data(), g.data());
        assert!(h.swap(&mut g).is_ok());
        let mut bad = Grid4Real::new(Vec4i::new(2, 2, 2, 2));
        assert!(h.copy_from(&bad, true).is_err());
        assert!(h.swap(&mut bad).is_err());
        assert_eq!(grid4d_max_diff(&g, &h), 0.0);
    }
    #[test] fn bounds_gradient_region() {
        let mut g = Grid4Real::new(Vec4i::new(4, 4, 4, 4));
        for t in 0..4 { for k in 0..4 { for j in 0..4 { for i in 0..4 {
            g.set(i, j, k, t, i as Real + 10.0 * j as Real + 100.0 * k as Real + 1000.0 * t as Real);
        } } } }
        let grad = get_gradient4d(&g, 2, 2, 2, 2);
        assert_eq!(grad, Vec4::new(2.0, 20.0, 200.0, 2000.0));
        let mut b = Grid4Real::new(Vec4i::new(4, 4, 4, 4));
        b.set_bound(9.0, 0);
        assert_eq!(b[(0, 2, 2, 2)], 9.0); assert_eq!(b[(2, 2, 2, 0)], 9.0); assert_eq!(b[(1, 1, 1, 1)], 0.0);
        let mut n = Grid4Real::new(Vec4i::new(4, 4, 4, 4));
        n.set(1, 1, 1, 1, 5.0);
        n.set_bound_neumann(0);
        assert_eq!(n[(0, 1, 1, 1)], 5.0);
        let mut r = Grid4Real::new(Vec4i::new(4, 4, 4, 4));
        set_region4d(&mut r, Vec4::new(1.0, 1.0, 1.0, 1.0), Vec4::new(2.0, 2.0, 2.0, 2.0), 3.0);
        assert_eq!(r[(1, 1, 1, 1)], 3.0); assert_eq!(r[(2, 2, 2, 2)], 3.0); assert_eq!(r[(3, 3, 3, 3)], 0.0);
    }
    #[test] fn components_slice_interpolate() {
        use crate::grid::RealGrid;
        let mut src = Grid4Vec4::new(Vec4i::new(3, 3, 3, 2));
        src.set_const(Vec4::new(1.0, 2.0, 3.0, 4.0));
        let mut dst = Grid4Real::new(Vec4i::new(3, 3, 3, 2));
        get_component4d(&src, &mut dst, 2);
        assert!(dst.data().iter().all(|v| *v == 3.0));
        let mut back = Grid4Vec4::new(Vec4i::new(3, 3, 3, 2));
        set_component4d(&dst, &mut back, 3);
        assert_eq!(back[(1, 1, 1, 1)].t, 3.0);
        let mut real_src = Grid4Real::new(Vec4i::new(3, 3, 3, 2));
        for t in 0..2 { for k in 0..3 { for j in 0..3 { for i in 0..3 { real_src.set(i, j, k, t, t as Real); } } } }
        let mut sl = RealGrid::new(Vec3i::new(3, 3, 3), true);
        get_slice_from4d(&real_src, 1, &mut sl);
        assert!(sl.data().iter().all(|v| *v == 1.0));
        get_slice_from4d(&real_src, 9, &mut sl);
        let mut tgt = Grid4Real::new(Vec4i::new(3, 3, 3, 2));
        interpolate_grid4d(&mut tgt, &real_src, Vec4::ZERO, Vec4::splat(1.0), Vec4::splat(-1.0));
        assert_eq!(tgt.data(), real_src.data());
        let mut vtgt = Grid4Vec4::new(Vec4i::new(3, 3, 3, 2));
        interpolate_grid4d_vec(&mut vtgt, &src, Vec4::ZERO, Vec4::splat(1.0), Vec4::splat(-1.0));
        assert!(vtgt.data().iter().all(|v| *v == Vec4::new(1.0, 2.0, 3.0, 4.0)));
    }
}