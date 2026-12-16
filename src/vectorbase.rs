//! Port of upstream source/util/vectorbase.h + vectorbase.cpp.
//!
//! Upstream default FLOATINGPOINT_PRECISION=1, so Real = f32 and
//! VECTOR_EPSILON = 1e-6. Vector3D<S> keeps the C++ name/shape
//! (public x/y/z, operator[] -> Index); toString() becomes
//! Display (same [%+4.6f,%+4.6f,%+4.6f] / [%d,%d,%d] formats).

use std::ops::{Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};

/// Upstream typedef float Real (precision 1).
pub type Real = f32;
/// Upstream VECTOR_EPSILON for precision 1.
pub const VECTOR_EPSILON: Real = 1e-6;
/// Upstream fallback M_PI.
pub const M_PI: Real = 3.1415926536;
/// Upstream fallback M_E.
pub const M_E: Real = 2.7182818284;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vector3D<S> {
    pub x: S,
    pub y: S,
    pub z: S,
}

/// Upstream typedef Vector3D<Real> Vec3.
pub type Vec3 = Vector3D<Real>;
/// Upstream typedef Vector3D<int> Vec3i.
pub type Vec3i = Vector3D<i32>;

impl<S: Copy> Vector3D<S> {
    pub fn new(x: S, y: S, z: S) -> Self { Self { x, y, z } }
    /// Upstream single-value constructor Vector3D(S v).
    pub fn splat(v: S) -> Self { Self { x: v, y: v, z: v } }
    pub fn to_array(self) -> [S; 3] { [self.x, self.y, self.z] }
    /// Upstream min() (smallest component).
    pub fn min(self) -> S where S: PartialOrd { if self.x < self.y { if self.x < self.z { self.x } else { self.z } } else if self.y < self.z { self.y } else { self.z } }
    /// Upstream max() (largest component).
    pub fn max(self) -> S where S: PartialOrd { if self.x > self.y { if self.x > self.z { self.x } else { self.z } } else if self.y > self.z { self.y } else { self.z } }
}

impl<S: Copy + PartialEq + Default> Vector3D<S> {
    /// Upstream empty(): all components zero.
    pub fn empty(self) -> bool { self.x == S::default() && self.y == S::default() && self.z == S::default() }
}

impl<S: Copy> From<[S; 3]> for Vector3D<S> { fn from(v: [S; 3]) -> Self { Self::new(v[0], v[1], v[2]) } }
impl<S: Copy> Index<usize> for Vector3D<S> { type Output = S; fn index(&self, i: usize) -> &S { match i { 0 => &self.x, 1 => &self.y, 2 => &self.z, _ => panic!("Vector3D index out of range") } } }
impl<S: Copy> IndexMut<usize> for Vector3D<S> { fn index_mut(&mut self, i: usize) -> &mut S { match i { 0 => &mut self.x, 1 => &mut self.y, 2 => &mut self.z, _ => panic!("Vector3D index out of range") } } }

impl Vec3 {
    /// Upstream Vector3D<float>::Zero.
    pub const ZERO: Vec3 = Vec3 { x: 0.0, y: 0.0, z: 0.0 };
    /// Upstream Vector3D<float>::Invalid (all NaN).
    pub const INVALID: Vec3 = Vec3 { x: f32::NAN, y: f32::NAN, z: f32::NAN };
    /// Upstream Vector3D<float>::isValid (no NaNs, via c_isnan).
    pub fn is_valid(self) -> bool { !self.x.is_nan() && !self.y.is_nan() && !self.z.is_nan() }
}
impl Vector3D<f64> {
    pub const ZERO: Vector3D<f64> = Vector3D { x: 0.0, y: 0.0, z: 0.0 };
    pub const INVALID: Vector3D<f64> = Vector3D { x: f64::NAN, y: f64::NAN, z: f64::NAN };
    pub fn is_valid(self) -> bool { !self.x.is_nan() && !self.y.is_nan() && !self.z.is_nan() }
}
impl Vec3i {
    pub const ZERO: Vec3i = Vec3i { x: 0, y: 0, z: 0 };
}

impl std::fmt::Display for Vec3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "[{:+.6},{:+.6},{:+.6}]", self.x, self.y, self.z) }
}
impl std::fmt::Display for Vec3i {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "[{},{},{}]", self.x, self.y, self.z) }
}

/// Upstream notZero: |f| > VECTOR_EPSILON.
pub fn not_zero(f: Real) -> bool { f.abs() > VECTOR_EPSILON }

macro_rules! vec_ops {
    ($S:ty) => {
        impl Add<Vector3D<$S>> for Vector3D<$S> { type Output = Self; fn add(self, o: Self) -> Self { Self::new(self.x+o.x, self.y+o.y, self.z+o.z) } }
        impl Add<$S> for Vector3D<$S> { type Output = Self; fn add(self, s: $S) -> Self { Self::new(self.x+s, self.y+s, self.z+s) } }
        impl Sub<Vector3D<$S>> for Vector3D<$S> { type Output = Self; fn sub(self, o: Self) -> Self { Self::new(self.x-o.x, self.y-o.y, self.z-o.z) } }
        impl Sub<$S> for Vector3D<$S> { type Output = Self; fn sub(self, s: $S) -> Self { Self::new(self.x-s, self.y-s, self.z-s) } }
        impl Mul<Vector3D<$S>> for Vector3D<$S> { type Output = Self; fn mul(self, o: Self) -> Self { Self::new(self.x*o.x, self.y*o.y, self.z*o.z) } }
        impl Mul<$S> for Vector3D<$S> { type Output = Self; fn mul(self, s: $S) -> Self { Self::new(self.x*s, self.y*s, self.z*s) } }
        impl Div<Vector3D<$S>> for Vector3D<$S> { type Output = Self; fn div(self, o: Self) -> Self { Self::new(self.x/o.x, self.y/o.y, self.z/o.z) } }
        impl Div<$S> for Vector3D<$S> { type Output = Self; fn div(self, s: $S) -> Self { Self::new(self.x/s, self.y/s, self.z/s) } }
        impl Neg for Vector3D<$S> { type Output = Self; fn neg(self) -> Self { Self::new(-self.x, -self.y, -self.z) } }
        impl AddAssign<Vector3D<$S>> for Vector3D<$S> { fn add_assign(&mut self, o: Self) { *self = *self + o; } }
        impl AddAssign<$S> for Vector3D<$S> { fn add_assign(&mut self, s: $S) { *self = *self + s; } }
        impl SubAssign<Vector3D<$S>> for Vector3D<$S> { fn sub_assign(&mut self, o: Self) { *self = *self - o; } }
        impl SubAssign<$S> for Vector3D<$S> { fn sub_assign(&mut self, s: $S) { *self = *self - s; } }
        impl MulAssign<Vector3D<$S>> for Vector3D<$S> { fn mul_assign(&mut self, o: Self) { *self = *self * o; } }
        impl MulAssign<$S> for Vector3D<$S> { fn mul_assign(&mut self, s: $S) { *self = *self * s; } }
        impl DivAssign<Vector3D<$S>> for Vector3D<$S> { fn div_assign(&mut self, o: Self) { *self = *self / o; } }
        impl DivAssign<$S> for Vector3D<$S> { fn div_assign(&mut self, s: $S) { *self = *self / s; } }
    };
}
vec_ops!(f32); vec_ops!(f64); vec_ops!(i32);

// scalar op vector (upstream templated S2 overloads, Real only)
impl Add<Vec3> for f32 { type Output = Vec3; fn add(self, v: Vec3) -> Vec3 { Vec3::new(self+v.x, self+v.y, self+v.z) } }
impl Sub<Vec3> for f32 { type Output = Vec3; fn sub(self, v: Vec3) -> Vec3 { Vec3::new(self-v.x, self-v.y, self-v.z) } }
impl Mul<Vec3> for f32 { type Output = Vec3; fn mul(self, v: Vec3) -> Vec3 { Vec3::new(self*v.x, self*v.y, self*v.z) } }
impl Div<Vec3> for f32 { type Output = Vec3; fn div(self, v: Vec3) -> Vec3 { Vec3::new(self/v.x, self/v.y, self/v.z) } }

fn cmin<S: PartialOrd>(a: S, b: S) -> S { if a < b { a } else { b } }
fn cmax<S: PartialOrd>(a: S, b: S) -> S { if a > b { a } else { b } }
/// Upstream vmin (componentwise, vec/vec).
pub fn vmin<S: Copy + PartialOrd>(a: Vector3D<S>, b: Vector3D<S>) -> Vector3D<S> { Vector3D::new(cmin(a.x,b.x), cmin(a.y,b.y), cmin(a.z,b.z)) }
/// Upstream vmin (vec/scalar).
pub fn vmin_s<S: Copy + PartialOrd>(a: Vector3D<S>, s: S) -> Vector3D<S> { Vector3D::new(cmin(a.x,s), cmin(a.y,s), cmin(a.z,s)) }
/// Upstream vmin (scalar/vec).
pub fn vmin_sv<S: Copy + PartialOrd>(s: S, b: Vector3D<S>) -> Vector3D<S> { Vector3D::new(cmin(s,b.x), cmin(s,b.y), cmin(s,b.z)) }
/// Upstream vmax (componentwise, vec/vec).
pub fn vmax<S: Copy + PartialOrd>(a: Vector3D<S>, b: Vector3D<S>) -> Vector3D<S> { Vector3D::new(cmax(a.x,b.x), cmax(a.y,b.y), cmax(a.z,b.z)) }
/// Upstream vmax (vec/scalar).
pub fn vmax_s<S: Copy + PartialOrd>(a: Vector3D<S>, s: S) -> Vector3D<S> { Vector3D::new(cmax(a.x,s), cmax(a.y,s), cmax(a.z,s)) }
/// Upstream vmax (scalar/vec).
pub fn vmax_sv<S: Copy + PartialOrd>(s: S, b: Vector3D<S>) -> Vector3D<S> { Vector3D::new(cmax(s,b.x), cmax(s,b.y), cmax(s,b.z)) }

/// Upstream dot.
pub fn dot<S: Copy + Add<Output=S> + Mul<Output=S>>(t: Vector3D<S>, v: Vector3D<S>) -> S { t.x*v.x + t.y*v.y + t.z*v.z }
/// Upstream cross.
pub fn cross<T: Copy + Mul<Output=T> + Sub<Output=T>>(t: Vector3D<T>, v: Vector3D<T>) -> Vector3D<T> { Vector3D::new(t.y*v.z - t.z*v.y, t.z*v.x - t.x*v.z, t.x*v.y - t.y*v.x) }
/// Upstream projectNormalTo (returns the projected vector).
pub fn project_normal_to(v: Vec3, n: Vec3) -> Vec3 { v - n * dot(v, n) }
/// Upstream normSquare.
pub fn norm_square(v: Vec3) -> Real { dot::<Real>(v, v) }
/// Upstream norm (clamped to 0 / 1 within VECTOR_EPSILON).
pub fn norm(v: Vec3) -> Real { let l = norm_square(v); if l <= VECTOR_EPSILON*VECTOR_EPSILON { 0.0 } else if (l-1.0).abs() < VECTOR_EPSILON*VECTOR_EPSILON { 1.0 } else { l.sqrt() } }
/// Upstream scalar compat norm(Real).
pub fn norm_scalar(v: Real) -> Real { v.abs() }
/// Upstream getNormalized.
pub fn get_normalized(v: Vec3) -> Vec3 { let l = norm_square(v); if (l-1.0).abs() < VECTOR_EPSILON*VECTOR_EPSILON { v } else if l > VECTOR_EPSILON*VECTOR_EPSILON { v * ((1.0f64 / (l as f64).sqrt()) as Real) } else { Vec3::ZERO } }
/// Upstream normalize: returns the norm, modifies v in place.
pub fn normalize(v: &mut Vec3) -> Real { let l = norm_square(*v); if (l-1.0).abs() < VECTOR_EPSILON*VECTOR_EPSILON { 1.0 } else if l > VECTOR_EPSILON*VECTOR_EPSILON { let n = l.sqrt(); *v = *v * ((1.0f64 / n as f64) as Real); n } else { *v = Vec3::ZERO; 0.0 } }
/// Upstream getOrthogonalVector.
pub fn get_orthogonal_vector(v: Vec3) -> Vec3 { let mut max_index = if v.x.abs() > v.y.abs() { 0usize } else { 1usize }; if v[max_index].abs() <= v.z.abs() { max_index = 2; } let mut o = Vec3::ZERO; o[(max_index+1)%3] = 1.0; let mut c = cross(v, o); normalize(&mut c); c }
/// Upstream vecToAngle.
pub fn vec_to_angle(v: Vec3, phi: &mut Real, theta: &mut Real) {
    if v.y.abs() < VECTOR_EPSILON { *theta = M_PI/2.0; } else if v.x.abs() < VECTOR_EPSILON && v.z.abs() < VECTOR_EPSILON { *theta = if v.y >= 0.0 { 0.0 } else { M_PI }; } else { *theta = (v.x*v.x+v.z*v.z).sqrt().atan2(v.y); if *theta < 0.0 { *theta += M_PI; } }
    if v.x.abs() < VECTOR_EPSILON { *phi = M_PI/2.0; } else { *phi = (v.z/v.x).atan(); } if *phi < 0.0 { *phi += M_PI; } if v.z.abs() < VECTOR_EPSILON { *phi = if v.x >= 0.0 { 0.0 } else { M_PI }; } else if v.z < 0.0 { *phi += M_PI; }
}
/// Upstream reflectVector.
pub fn reflect_vector(t: Vec3, n: Vec3) -> Vec3 { let nn = if dot(t, n) > 0.0 { -n } else { n }; t - nn * (2.0 * dot(nn, t)) }
/// Upstream refractVector (Heckbert method); ref_refl set to 1 on total reflection.
pub fn refract_vector(t: Vec3, normal: Vec3, nt: Real, nair: Real, ref_refl: &mut i32) -> Vec3 { let eta = nair/nt; let n = -dot(t, normal); let tt = 1.0 + eta*eta*(n*n-1.0); if tt < 0.0 { *ref_refl = 1; t } else { let tt2 = eta*n - tt.sqrt(); t*eta + normal*tt2 } }

/// Upstream toVec3.
pub fn to_vec3<T: Copy>(v: &[T; 3]) -> Vec3 where f32: From<T> { Vec3::new(f32::from(v[0]), f32::from(v[1]), f32::from(v[2])) }
/// Upstream toVec3i from an array.
pub fn to_vec3i<T: Copy>(v: &[T; 3]) -> Vec3i where i32: From<T> { Vec3i::new(i32::from(v[0]), i32::from(v[1]), i32::from(v[2])) }
/// Upstream toVec3i(T,T,T) (truncating cast).
pub fn to_vec3i3(v0: Real, v1: Real, v2: Real) -> Vec3i { Vec3i::new(v0 as i32, v1 as i32, v2 as i32) }
/// Upstream toVec3iRound.
pub fn to_vec3i_round(v: Vec3) -> Vec3i { Vec3i::new(v.x.round() as i32, v.y.round() as i32, v.z.round() as i32) }
/// Upstream toVec3iChecked: Err mirrors upstream errMsg throw.
pub fn to_vec3i_checked(v: Vec3) -> Result<Vec3i, String> { let mut ret = Vec3i::ZERO; for i in 0..3 { let a = v[i]; if (a-(a+0.5).floor()).abs() > 1e-5 { return Err("argument is not an int, cannot convert".into()); } ret[i] = (a+0.5) as i32; } Ok(ret) }
/// Upstream toVec3d.
pub fn to_vec3d(v: Vec3) -> Vector3D<f64> { Vector3D::new(v.x as f64, v.y as f64, v.z as f64) }
/// Upstream toVec3f.
pub fn to_vec3f(v: Vector3D<f64>) -> Vec3 { Vec3::new(v.x as f32, v.y as f32, v.z as f32) }
fn clamp1(val: Real, vmin_: Real, vmax_: Real) -> Real { if val < vmin_ { vmin_ } else if val > vmax_ { vmax_ } else { val } }
/// Upstream clamp<Vec3> specialization.
pub fn clamp_vec3(a: Vec3, b: Vec3, c: Vec3) -> Vec3 { Vec3::new(clamp1(a.x,b.x,c.x), clamp1(a.y,b.y,c.y), clamp1(a.z,b.z,c.z)) }
fn sd(a: Real, b: Real) -> Real { if b != 0.0 { a/b } else { a } }
/// Upstream safeDivide<Vec3>: componentwise b ? a/b : a.
pub fn safe_divide_vec3(a: Vec3, b: Vec3) -> Vec3 { Vec3::new(sd(a.x,b.x), sd(a.y,b.y), sd(a.z,b.z)) }
fn nm(a: Real, b: Real) -> Real { let c = a % b; if c < 0.0 { c+b } else { c } }
/// Upstream nmod<Vec3>: componentwise negative-safe modulo.
pub fn nmod_vec3(a: Vec3, b: Vec3) -> Vec3 { Vec3::new(nm(a.x,b.x), nm(a.y,b.y), nm(a.z,b.z)) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn basic_ops() { let a = Vec3::new(1.0,2.0,3.0); let b = Vec3::new(4.0,5.0,6.0); assert_eq!(a+b, Vec3::new(5.0,7.0,9.0)); assert_eq!(a*2.0, Vec3::new(2.0,4.0,6.0)); assert_eq!(2.0*a, Vec3::new(2.0,4.0,6.0)); assert_eq!(-a, Vec3::new(-1.0,-2.0,-3.0)); assert_eq!(a[1], 2.0); assert_eq!(a.min(), 1.0); assert_eq!(a.max(), 3.0); assert!(Vec3::ZERO.empty()); assert!(!a.empty()); }
    #[test] fn dot_cross_norm() { assert_eq!(dot(Vec3::new(1.0,2.0,3.0), Vec3::new(4.0,5.0,6.0)), 32.0); assert_eq!(cross(Vec3::new(1.0,0.0,0.0), Vec3::new(0.0,1.0,0.0)), Vec3::new(0.0,0.0,1.0)); assert!((norm(Vec3::new(3.0,4.0,0.0))-5.0).abs() < 1e-6); assert_eq!(norm(Vec3::ZERO), 0.0); assert_eq!(norm(Vec3::new(1.0,0.0,0.0)), 1.0); }
    #[test] fn normalize_and_orth() { let mut v = Vec3::new(0.0,3.0,4.0); let n = normalize(&mut v); assert!((n-5.0).abs() < 1e-6); assert!((norm(v)-1.0).abs() < 1e-6); let mut z = Vec3::ZERO; assert_eq!(normalize(&mut z), 0.0); assert_eq!(get_normalized(Vec3::ZERO), Vec3::ZERO); let o = get_orthogonal_vector(Vec3::new(1.0,2.0,3.0)); assert!(dot(o, Vec3::new(1.0,2.0,3.0)).abs() < 1e-5); }
    #[test] fn reflect_refract() { let r = reflect_vector(Vec3::new(1.0,-1.0,0.0), Vec3::new(0.0,1.0,0.0)); assert!((r.x-1.0).abs()<1e-6 && (r.y-1.0).abs()<1e-6); let mut rr = 0; let out = refract_vector(Vec3::new(0.0,0.0,-1.0), Vec3::new(0.0,0.0,1.0), 1.5, 1.0, &mut rr); assert_eq!(rr, 0); assert!(out.is_valid()); }
    #[test] fn display_and_valid() { assert_eq!(format!("{}", Vec3::new(1.0,-2.0,3.5)), "[+1.000000,-2.000000,+3.500000]"); assert_eq!(format!("{}", Vec3i::new(1,2,3)), "[1,2,3]"); assert!(Vec3::new(1.0,2.0,3.0).is_valid()); assert!(!Vec3::INVALID.is_valid()); assert!(not_zero(1.0)); assert!(!not_zero(0.0)); }
    #[test] fn conversions() { assert_eq!(to_vec3i_checked(Vec3::new(1.0,2.0,3.0)).unwrap(), Vec3i::new(1,2,3)); assert!(to_vec3i_checked(Vec3::new(1.3,2.0,3.0)).is_err()); assert_eq!(to_vec3i_round(Vec3::new(1.4,2.6,3.5)), Vec3i::new(1,3,4)); assert_eq!(vmin(Vec3::new(1.0,5.0,3.0), Vec3::new(2.0,4.0,3.0)), Vec3::new(1.0,4.0,3.0)); assert_eq!(clamp_vec3(Vec3::new(-1.0,5.0,3.0), Vec3::ZERO, Vec3::splat(4.0)), Vec3::new(0.0,4.0,3.0)); assert_eq!(nmod_vec3(Vec3::new(-1.0,7.0,3.0), Vec3::splat(3.0)), Vec3::new(2.0,1.0,0.0)); assert_eq!(safe_divide_vec3(Vec3::new(6.0,6.0,6.0), Vec3::new(2.0,0.0,3.0)), Vec3::new(3.0,6.0,2.0)); }
    #[test] fn angle() { let (mut phi, mut th) = (0.0,0.0); vec_to_angle(Vec3::new(0.0,1.0,0.0), &mut phi, &mut th); assert_eq!(th, 0.0); }
    #[test] fn vec3i_ops() { let a = Vec3i::new(1,2,3); let mut b = a; b += Vec3i::splat(1); assert_eq!(b, Vec3i::new(2,3,4)); assert_eq!(a[0], 1); assert_eq!(vmax(a, Vec3i::new(0,5,2)), Vec3i::new(1,5,3)); }
}