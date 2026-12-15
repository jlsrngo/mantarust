//! Port of upstream source/util/vector4d.h + vector4d.cpp.
//! Pulled forward out of roadmap step 17 because grid4d depends on Vec4.
//! Mirrors vectorbase (Vector3D): public x/y/z/t, Index access,
//! toString() -> Display ("[%+4.6f,...]" / "[%d,%d,%d,%d]").
//! Also ports the header's 4D trilinear interpol4d (BUILD_INDEX_4D).

use crate::general::{clamp as scalar_clamp, Error, NMod, SafeDivide};
use crate::interpol::InterpCell;
use crate::vectorbase::{Real, Vec3, Vec3i, VECTOR_EPSILON};
use std::ops::{Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};

/// Upstream template<class S> class Vector4D.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vector4D<S> {
    pub x: S,
    pub y: S,
    pub z: S,
    pub t: S,
}
/// Upstream typedef Vector4D<Real> Vec4.
pub type Vec4 = Vector4D<Real>;
/// Upstream typedef Vector4D<int> Vec4i.
pub type Vec4i = Vector4D<i32>;

impl<S: Copy> Vector4D<S> {
    pub fn new(x: S, y: S, z: S, t: S) -> Self { Self { x, y, z, t } }
    /// Upstream single-value constructor.
    pub fn splat(v: S) -> Self { Self { x: v, y: v, z: v, t: v } }
    pub fn to_array(self) -> [S; 4] { [self.x, self.y, self.z, self.t] }
}
impl<S: Copy + PartialEq + Default> Vector4D<S> {
    /// Upstream empty().
    pub fn empty(self) -> bool { self.x == S::default() && self.y == S::default() && self.z == S::default() && self.t == S::default() }
}
impl<S: Copy> From<[S; 4]> for Vector4D<S> { fn from(v: [S; 4]) -> Self { Self::new(v[0], v[1], v[2], v[3]) } }
impl<S: Copy> Index<usize> for Vector4D<S> {
    type Output = S;
    fn index(&self, i: usize) -> &S { match i { 0 => &self.x, 1 => &self.y, 2 => &self.z, 3 => &self.t, _ => panic!("Vector4D index out of range") } }
}
impl<S: Copy> IndexMut<usize> for Vector4D<S> {
    fn index_mut(&mut self, i: usize) -> &mut S { match i { 0 => &mut self.x, 1 => &mut self.y, 2 => &mut self.z, 3 => &mut self.t, _ => panic!("Vector4D index out of range") } }
}
impl Vec4 {
    pub const ZERO: Vec4 = Vec4 { x: 0.0, y: 0.0, z: 0.0, t: 0.0 };
    pub const INVALID: Vec4 = Vec4 { x: f32::NAN, y: f32::NAN, z: f32::NAN, t: f32::NAN };
    pub fn is_valid(self) -> bool { !self.x.is_nan() && !self.y.is_nan() && !self.z.is_nan() && !self.t.is_nan() }
}
impl Vector4D<f64> {
    pub const ZERO: Vector4D<f64> = Vector4D { x: 0.0, y: 0.0, z: 0.0, t: 0.0 };
    pub const INVALID: Vector4D<f64> = Vector4D { x: f64::NAN, y: f64::NAN, z: f64::NAN, t: f64::NAN };
    pub fn is_valid(self) -> bool { !self.x.is_nan() && !self.y.is_nan() && !self.z.is_nan() && !self.t.is_nan() }
}
impl Vec4i {
    pub const ZERO: Vec4i = Vec4i { x: 0, y: 0, z: 0, t: 0 };
}
impl std::fmt::Display for Vec4 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "[{:+.6},{:+.6},{:+.6},{:+.6}]", self.x, self.y, self.z, self.t) }
}
impl std::fmt::Display for Vec4i {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "[{},{},{},{}]", self.x, self.y, self.z, self.t) }
}
impl From<Vec3> for Vec4 {
    fn from(v: Vec3) -> Self { Vec4::new(v.x, v.y, v.z, 0.0) }
}
impl From<Vec3i> for Vec4 {
    fn from(v: Vec3i) -> Self { Vec4::new(v.x as Real, v.y as Real, v.z as Real, 0.0) }
}
impl From<Vec4i> for Vec4 {
    fn from(v: Vec4i) -> Self { Vec4::new(v.x as Real, v.y as Real, v.z as Real, v.t as Real) }
}

macro_rules! vec4_ops {
    ($S:ty) => {
        impl Add<Vector4D<$S>> for Vector4D<$S> { type Output = Self; fn add(self, o: Self) -> Self { Self::new(self.x+o.x, self.y+o.y, self.z+o.z, self.t+o.t) } }
        impl Add<$S> for Vector4D<$S> { type Output = Self; fn add(self, s: $S) -> Self { Self::new(self.x+s, self.y+s, self.z+s, self.t+s) } }
        impl Sub<Vector4D<$S>> for Vector4D<$S> { type Output = Self; fn sub(self, o: Self) -> Self { Self::new(self.x-o.x, self.y-o.y, self.z-o.z, self.t-o.t) } }
        impl Sub<$S> for Vector4D<$S> { type Output = Self; fn sub(self, s: $S) -> Self { Self::new(self.x-s, self.y-s, self.z-s, self.t-s) } }
        impl Mul<Vector4D<$S>> for Vector4D<$S> { type Output = Self; fn mul(self, o: Self) -> Self { Self::new(self.x*o.x, self.y*o.y, self.z*o.z, self.t*o.t) } }
        impl Mul<$S> for Vector4D<$S> { type Output = Self; fn mul(self, s: $S) -> Self { Self::new(self.x*s, self.y*s, self.z*s, self.t*s) } }
        impl Div<Vector4D<$S>> for Vector4D<$S> { type Output = Self; fn div(self, o: Self) -> Self { Self::new(self.x/o.x, self.y/o.y, self.z/o.z, self.t/o.t) } }
        impl Div<$S> for Vector4D<$S> { type Output = Self; fn div(self, s: $S) -> Self { Self::new(self.x/s, self.y/s, self.z/s, self.t/s) } }
        impl Neg for Vector4D<$S> { type Output = Self; fn neg(self) -> Self { Self::new(-self.x, -self.y, -self.z, -self.t) } }
        impl AddAssign<Vector4D<$S>> for Vector4D<$S> { fn add_assign(&mut self, o: Self) { *self = *self + o; } }
        impl AddAssign<$S> for Vector4D<$S> { fn add_assign(&mut self, s: $S) { *self = *self + s; } }
        impl SubAssign<Vector4D<$S>> for Vector4D<$S> { fn sub_assign(&mut self, o: Self) { *self = *self - o; } }
        impl SubAssign<$S> for Vector4D<$S> { fn sub_assign(&mut self, s: $S) { *self = *self - s; } }
        impl MulAssign<Vector4D<$S>> for Vector4D<$S> { fn mul_assign(&mut self, o: Self) { *self = *self * o; } }
        impl MulAssign<$S> for Vector4D<$S> { fn mul_assign(&mut self, s: $S) { *self = *self * s; } }
        impl DivAssign<Vector4D<$S>> for Vector4D<$S> { fn div_assign(&mut self, o: Self) { *self = *self / o; } }
        impl DivAssign<$S> for Vector4D<$S> { fn div_assign(&mut self, s: $S) { *self = *self / s; } }
    };
}
vec4_ops!(f32); vec4_ops!(f64); vec4_ops!(i32);

impl Add<Vec4> for f32 { type Output = Vec4; fn add(self, v: Vec4) -> Vec4 { Vec4::new(self+v.x, self+v.y, self+v.z, self+v.t) } }
impl Sub<Vec4> for f32 { type Output = Vec4; fn sub(self, v: Vec4) -> Vec4 { Vec4::new(self-v.x, self-v.y, self-v.z, self-v.t) } }
impl Mul<Vec4> for f32 { type Output = Vec4; fn mul(self, v: Vec4) -> Vec4 { Vec4::new(self*v.x, self*v.y, self*v.z, self*v.t) } }
impl Div<Vec4> for f32 { type Output = Vec4; fn div(self, v: Vec4) -> Vec4 { Vec4::new(self/v.x, self/v.y, self/v.z, self/v.t) } }

/// Upstream dot (4D overload; distinct from vectorbase::dot for Vec3).
pub fn dot4<S: Copy + Add<Output=S> + Mul<Output=S>>(t: Vector4D<S>, v: Vector4D<S>) -> S { t.x*v.x + t.y*v.y + t.z*v.z + t.t*v.t }
/// Upstream normSquare (4D).
pub fn norm_square4(v: Vec4) -> Real { dot4::<Real>(v, v) }
/// Upstream norm (4D): unit-clamped only (no zero clamp, unlike Vec3).
pub fn norm4(v: Vec4) -> Real { let l = norm_square4(v); if (l - 1.0).abs() < VECTOR_EPSILON * VECTOR_EPSILON { 1.0 } else { l.sqrt() } }
/// Upstream getNormalized (4D).
pub fn get_normalized4(v: Vec4) -> Vec4 {
    let l = norm_square4(v);
    if (l - 1.0).abs() < VECTOR_EPSILON * VECTOR_EPSILON { v }
    else if l > VECTOR_EPSILON * VECTOR_EPSILON { v * (1.0 / l.sqrt()) }
    else { Vec4::ZERO }
}
/// Upstream normalize (4D).
pub fn normalize4(v: &mut Vec4) -> Real {
    let l = norm_square4(*v);
    if (l - 1.0).abs() < VECTOR_EPSILON * VECTOR_EPSILON { 1.0 }
    else if l > VECTOR_EPSILON * VECTOR_EPSILON { let n = l.sqrt(); *v = *v * (1.0 / n); n }
    else { *v = Vec4::ZERO; 0.0 }
}
/// Upstream toVec4.
pub fn to_vec4<T: Copy>(v: &[T; 4]) -> Vec4 where Real: From<T> { Vec4::new(Real::from(v[0]), Real::from(v[1]), Real::from(v[2]), Real::from(v[3])) }
/// Upstream toVec4i.
pub fn to_vec4i<T: Copy>(v: &[T; 4]) -> Vec4i where i32: From<T> { Vec4i::new(i32::from(v[0]), i32::from(v[1]), i32::from(v[2]), i32::from(v[3])) }
/// Upstream clamp<Vec4> specialization.
pub fn clamp_vec4(a: Vec4, b: Vec4, c: Vec4) -> Vec4 { Vec4::new(scalar_clamp(a.x, b.x, c.x), scalar_clamp(a.y, b.y, c.y), scalar_clamp(a.z, b.z, c.z), scalar_clamp(a.t, b.t, c.t)) }
/// Upstream safeDivide<Vec4> specialization.
pub fn safe_divide_vec4(a: Vec4, b: Vec4) -> Vec4 { Vec4::new(a.x.safe_divide(b.x), a.y.safe_divide(b.y), a.z.safe_divide(b.z), a.t.safe_divide(b.t)) }
/// Upstream nmod<Vec4> specialization.
pub fn nmod_vec4(a: Vec4, b: Vec4) -> Vec4 { Vec4::new(a.x.nmod(b.x), a.y.nmod(b.y), a.z.nmod(b.z), a.t.nmod(b.t)) }

// --- 4D interpolation (upstream header section) ---

/// Upstream checkIndexInterpol4d (int idx; upstream > bound kept).
pub fn check_index_interpol4d(size: Vec4i, idx: i32) -> Result<(), Error> {
    if idx < 0 || idx > size.x * size.y * size.z * size.t {
        return Err(Error::new(format!("Grid interpol4d dim {} : index {} out of bound ", size, idx)));
    }
    Ok(())
}

/// Upstream interpol4d<T> (quadlinear, cell-centered at +0.5 offsets).
pub fn interpol4d<T: InterpCell>(data: &[T], size: Vec4i, sz_stride: i64, st_stride: i64, pos: Vec4) -> T {
    let (px, py, pz, pt) = (pos.x - 0.5, pos.y - 0.5, pos.z - 0.5, pos.t - 0.5);
    let (mut xi, mut yi, mut zi, mut ti) = (px as i32, py as i32, pz as i32, pt as i32);
    let (mut s1, mut t1, mut f1, mut g1) = (px - xi as Real, py - yi as Real, pz - zi as Real, pt - ti as Real);
    let (mut s0, mut t0, mut f0, mut g0) = (1.0 - s1, 1.0 - t1, 1.0 - f1, 1.0 - g1);
    if px < 0.0 { xi = 0; s0 = 1.0; s1 = 0.0; }
    if py < 0.0 { yi = 0; t0 = 1.0; t1 = 0.0; }
    if pz < 0.0 { zi = 0; f0 = 1.0; f1 = 0.0; }
    if pt < 0.0 { ti = 0; g0 = 1.0; g1 = 0.0; }
    if xi >= size.x - 1 { xi = size.x - 2; s0 = 0.0; s1 = 1.0; }
    if yi >= size.y - 1 { yi = size.y - 2; t0 = 0.0; t1 = 1.0; }
    if zi >= size.z - 1 { zi = size.z - 2; f0 = 0.0; f1 = 1.0; }
    if ti >= size.t - 1 { ti = size.t - 2; g0 = 0.0; g1 = 1.0; }
    let (sx_, sy_) = (1i64, size.x as i64);
    let idx = xi as i64 + sy_ * yi as i64 + sz_stride * zi as i64 + st_stride * ti as i64;
    let g = |off: i64| data[(idx + off) as usize];
    let m = |a: T, b: T, w0: Real, w1: Real| a.mul_real(w0).add_cell(b.mul_real(w1));
    let plane = |base: i64| {
        m(m(g(base), g(base + sy_), t0, t1), m(g(base + sx_), g(base + sx_ + sy_), t0, t1), s0, s1).mul_real(f0)
            .add_cell(m(m(g(base + sz_stride), g(base + sy_ + sz_stride), t0, t1), m(g(base + sx_ + sz_stride), g(base + sx_ + sy_ + sz_stride), t0, t1), s0, s1).mul_real(f1))
    };
    plane(0).mul_real(g0).add_cell(plane(st_stride).mul_real(g1))
}

impl InterpCell for Vec4 {
    fn mul_real(self, r: Real) -> Self { self * r }
    fn add_cell(self, o: Self) -> Self { self + o }
}
impl crate::interpol::CubicCell for Vec4 { fn sub_cell(self, o: Self) -> Self { self - o } }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn basic_ops() {
        let a = Vec4::new(1.0, 2.0, 3.0, 4.0);
        let b = Vec4::new(4.0, 5.0, 6.0, 7.0);
        assert_eq!(a + b, Vec4::new(5.0, 7.0, 9.0, 11.0));
        assert_eq!(a * 2.0, Vec4::new(2.0, 4.0, 6.0, 8.0));
        assert_eq!(2.0 * a, Vec4::new(2.0, 4.0, 6.0, 8.0));
        assert_eq!(-a, Vec4::new(-1.0, -2.0, -3.0, -4.0));
        assert_eq!(a[3], 4.0);
        assert!(Vec4::ZERO.empty());
        assert_eq!(dot4(a, b), 1.0 * 4.0 + 2.0 * 5.0 + 3.0 * 6.0 + 4.0 * 7.0);
        assert_eq!(norm_square4(Vec4::new(1.0, 2.0, 2.0, 0.0)), 9.0);
        assert_eq!(norm4(Vec4::new(1.0, 2.0, 2.0, 0.0)), 3.0);
        let mut v = Vec4::new(0.0, 3.0, 4.0, 0.0);
        assert_eq!(normalize4(&mut v), 5.0);
        assert_eq!(get_normalized4(Vec4::ZERO), Vec4::ZERO);
    }
    #[test] fn display_valid_conv() {
        assert_eq!(format!("{}", Vec4::new(1.0, -2.0, 3.5, 0.0)), "[+1.000000,-2.000000,+3.500000,+0.000000]");
        assert_eq!(format!("{}", Vec4i::new(1, 2, 3, 4)), "[1,2,3,4]");
        assert!(Vec4::new(1.0, 2.0, 3.0, 4.0).is_valid());
        assert!(!Vec4::INVALID.is_valid());
        assert_eq!(clamp_vec4(Vec4::new(-1.0, 5.0, 3.0, 9.0), Vec4::ZERO, Vec4::splat(4.0)), Vec4::new(0.0, 4.0, 3.0, 4.0));
        assert_eq!(safe_divide_vec4(Vec4::splat(6.0), Vec4::new(2.0, 0.0, 3.0, 1.0)), Vec4::new(3.0, 6.0, 2.0, 6.0));
        assert_eq!(Vec4::from(Vec3::new(1.0, 2.0, 3.0)), Vec4::new(1.0, 2.0, 3.0, 0.0));
        assert_eq!(Vec4::from(Vec4i::new(1, 2, 3, 4)), Vec4::new(1.0, 2.0, 3.0, 4.0));
        assert_eq!(to_vec4i(&[1i32, 2, 3, 4]), Vec4i::new(1, 2, 3, 4));
    }
    #[test] fn interpol4d_linear() {
        // size (2,2,2,2), value = i + 10j + 100k + 1000t at each corner
        let size = Vec4i::new(2, 2, 2, 2);
        let mut d = vec![0.0f32; 16];
        for t in 0..2 { for k in 0..2 { for j in 0..2 { for i in 0..2 {
            d[i + 2 * j + 4 * k + 8 * t] = i as Real + 10.0 * j as Real + 100.0 * k as Real + 1000.0 * t as Real;
        } } } }
        // center of cell (0,0,0,0) is (0.5,0.5,0.5,0.5); pos (1,1,1,1) is the mean of all corners (0.5 each weight)
        let v = interpol4d(&d, size, 4, 8, Vec4::new(1.0, 1.0, 1.0, 1.0));
        assert!((v - (0.5 + 5.0 + 50.0 + 500.0)).abs() < 1e-4, "{v}");
        // clamped outside -> corner (0,0,0,0) value 0
        let v2 = interpol4d(&d, size, 4, 8, Vec4::new(-3.0, 0.5, 0.5, 0.5));
        assert!(v2.abs() < 1e-6, "{v2}");
        assert!(check_index_interpol4d(size, 16).is_ok());
        assert!(check_index_interpol4d(size, 17).is_err());
    }
}