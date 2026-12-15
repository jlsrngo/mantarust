//! Port of upstream source/util/matrixbase.h (GPL upstream file; kept
//! under this repo's Apache-2.0 umbrella with upstream attribution —
//! see file header note in the C++ original, Copyright 2015 Kiwon Um).
//! Matrix*Vector for Real matrices is mul_vec() (upstream operator*).

use crate::vectorbase::{Real, Vec3};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Sub, SubAssign};

/// Upstream template<typename T> class Matrix3x3 (default = identity for Real).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matrix3x3<T> {
    pub v00: T, pub v01: T, pub v02: T,
    pub v10: T, pub v11: T, pub v12: T,
    pub v20: T, pub v21: T, pub v22: T,
}
impl<T: Copy> Matrix3x3<T> {
    pub fn new(p00: T, p01: T, p02: T, p10: T, p11: T, p12: T, p20: T, p21: T, p22: T) -> Self {
        Self { v00: p00, v01: p01, v02: p02, v10: p10, v11: p11, v12: p12, v20: p20, v21: p21, v22: p22 }
    }
    pub fn at(&self, r: usize, c: usize) -> T {
        match (r, c) {
            (0, 0) => self.v00, (0, 1) => self.v01, (0, 2) => self.v02,
            (1, 0) => self.v10, (1, 1) => self.v11, (1, 2) => self.v12,
            (2, 0) => self.v20, (2, 1) => self.v21, (2, 2) => self.v22,
            _ => panic!("Matrix3x3 index out of range"),
        }
    }
    pub fn set_at(&mut self, r: usize, c: usize, val: T) {
        match (r, c) {
            (0, 0) => self.v00 = val, (0, 1) => self.v01 = val, (0, 2) => self.v02 = val,
            (1, 0) => self.v10 = val, (1, 1) => self.v11 = val, (1, 2) => self.v12 = val,
            (2, 0) => self.v20 = val, (2, 1) => self.v21 = val, (2, 2) => self.v22 = val,
            _ => panic!("Matrix3x3 index out of range"),
        }
    }
    pub fn transposed(&self) -> Self {
        Self::new(self.v00, self.v10, self.v20, self.v01, self.v11, self.v21, self.v02, self.v12, self.v22)
    }
}
impl Matrix3x3<Real> {
    /// Upstream from_diagonal(Vec3) constructor.
    pub fn from_diagonal(diag: Vec3) -> Self {
        Self::new(diag.x, 0.0, 0.0, 0.0, diag.y, 0.0, 0.0, 0.0, diag.z)
    }
    /// Upstream from_columns(c0, c1, c2) constructor.
    pub fn from_columns(c0: Vec3, c1: Vec3, c2: Vec3) -> Self {
        Self::new(c0.x, c1.x, c2.x, c0.y, c1.y, c2.y, c0.z, c1.z, c2.z)
    }
    /// Upstream default constructor: identity.
    pub fn identity() -> Self { Self::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) }
    pub fn trace(&self) -> Real { self.v00 + self.v11 + self.v22 }
    pub fn sum_sqr(&self) -> Real {
        self.v00 * self.v00 + self.v01 * self.v01 + self.v02 * self.v02
            + self.v10 * self.v10 + self.v11 * self.v11 + self.v12 * self.v12
            + self.v20 * self.v20 + self.v21 * self.v21 + self.v22 * self.v22
    }
    pub fn determinant(&self) -> Real {
        self.v00 * self.v11 * self.v22 - self.v00 * self.v12 * self.v21
            + self.v01 * self.v12 * self.v20 - self.v01 * self.v10 * self.v22
            + self.v02 * self.v10 * self.v21 - self.v02 * self.v11 * self.v20
    }
    pub fn transpose(&mut self) { *self = self.transposed(); }
    pub fn inverse(&self) -> Self {
        let det = self.determinant();
        let idet = 1.0 / det;
        let (v00, v01, v02, v10, v11, v12, v20, v21, v22) = (self.v00, self.v01, self.v02, self.v10, self.v11, self.v12, self.v20, self.v21, self.v22);
        Self::new(
            idet * (v11 * v22 - v12 * v21), idet * (v02 * v21 - v01 * v22), idet * (v01 * v12 - v02 * v11),
            idet * (v12 * v20 - v10 * v22), idet * (v00 * v22 - v02 * v20), idet * (v02 * v10 - v00 * v12),
            idet * (v10 * v21 - v11 * v20), idet * (v01 * v20 - v00 * v21), idet * (v00 * v11 - v01 * v10))
    }
    pub fn invert(&mut self) { *self = self.inverse(); }
    pub fn get_inverse(&self, inv: &mut Matrix3x3<Real>) -> bool {
        if self.determinant() == 0.0 { return false; }
        *inv = self.inverse();
        true
    }
    /// Upstream normOne (max absolute column sum).
    pub fn norm_one(&self) -> Real {
        (self.v00.abs() + self.v10.abs() + self.v20.abs())
            .max(self.v01.abs() + self.v11.abs() + self.v21.abs())
            .max(self.v02.abs() + self.v12.abs() + self.v22.abs())
    }
    /// Upstream normInf (max absolute row sum).
    pub fn norm_inf(&self) -> Real {
        (self.v00.abs() + self.v01.abs() + self.v02.abs())
            .max(self.v10.abs() + self.v11.abs() + self.v12.abs())
            .max(self.v20.abs() + self.v21.abs() + self.v22.abs())
    }
    /// Upstream eigenvalues() (Cardano form; h==0 branch keeps upstream sign overwrite).
    pub fn eigenvalues(&self) -> Vec3 {
        let (v00, v01, v02, v10, v11, v12, v20, v21, v22) = (self.v00, self.v01, self.v02, self.v10, self.v11, self.v12, self.v20, self.v21, self.v22);
        let b = -v00 - v11 - v22;
        let c = v00 * (v11 + v22) + v11 * v22 - v12 * v21 - v01 * v10 - v02 * v20;
        let d = -v00 * (v11 * v22 - v12 * v21) - v20 * (v01 * v12 - v11 * v02) - v10 * (v02 * v21 - v22 * v01);
        let f = (3.0 * c - b * b) / 3.0;
        let g = (2.0 * b * b * b - 9.0 * b * c + 27.0 * d) / 27.0;
        let h = g * g / 4.0 + f * f * f / 27.0;
        let mut eigen = Vec3::ZERO;
        if h > 0.0 {
            let mut r = -g / 2.0 + h.sqrt();
            let sign_r;
            if r < 0.0 { r = -r; sign_r = -1.0; } else { sign_r = 1.0; }
            let s = sign_r * r.powf(1.0 / 3.0);
            let mut t = -g / 2.0 - h.sqrt();
            let sign_t;
            if t < 0.0 { t = -t; sign_t = -1.0; } else { sign_t = 1.0; }
            let u = sign_t * t.powf(1.0 / 3.0);
            eigen.x = (s + u) - b / 3.0;
        } else if h == 0.0 {
            let mut dd = d;
            let mut sign = 1.0f32;
            if dd < 0.0 { dd = -dd; sign = -1.0; }
            sign = 1.0; // upstream overwrites sign unconditionally (kept)
            eigen.x = -1.0 * sign * dd.powf(1.0 / 3.0);
        } else {
            let i = (g * g / 4.0 - h).sqrt();
            let j = i.powf(1.0 / 3.0);
            let k = (-g / (2.0 * i)).acos();
            let l = -j;
            let m = (k / 3.0).cos();
            let n = 3.0f32.sqrt() * (k / 3.0).sin();
            let p = -b / 3.0;
            eigen.x = 2.0 * j * m + p;
            eigen.y = l * (m + n) + p;
            eigen.z = l * (m - n) + p;
        }
        eigen
    }
    /// Upstream operator*(Vector3D).
    pub fn mul_vec(&self, v: Vec3) -> Vec3 {
        Vec3::new(self.v00 * v.x + self.v01 * v.y + self.v02 * v.z,
                  self.v10 * v.x + self.v11 * v.y + self.v12 * v.z,
                  self.v20 * v.x + self.v21 * v.y + self.v22 * v.z)
    }
    /// Upstream transposedMul(Vector3D): M^T * v.
    pub fn transposed_mul_vec(&self, v: Vec3) -> Vec3 {
        Vec3::new(self.v00 * v.x + self.v10 * v.y + self.v20 * v.z,
                  self.v01 * v.x + self.v11 * v.y + self.v21 * v.z,
                  self.v02 * v.x + self.v12 * v.y + self.v22 * v.z)
    }
    /// Upstream transposedMul(Matrix): M^T * m.
    pub fn transposed_mul_mat(&self, m: &Matrix3x3<Real>) -> Self {
        Self::new(
            self.v00 * m.v00 + self.v10 * m.v10 + self.v20 * m.v20,
            self.v00 * m.v01 + self.v10 * m.v11 + self.v20 * m.v21,
            self.v00 * m.v02 + self.v10 * m.v12 + self.v20 * m.v22,
            self.v01 * m.v00 + self.v11 * m.v10 + self.v21 * m.v20,
            self.v01 * m.v01 + self.v11 * m.v11 + self.v21 * m.v21,
            self.v01 * m.v02 + self.v11 * m.v12 + self.v21 * m.v22,
            self.v02 * m.v00 + self.v12 * m.v10 + self.v22 * m.v20,
            self.v02 * m.v01 + self.v12 * m.v11 + self.v22 * m.v21,
            self.v02 * m.v02 + self.v12 * m.v12 + self.v22 * m.v22)
    }
    /// Upstream mulTranspose(m): M * m^T.
    pub fn mul_transpose(&self, m: &Matrix3x3<Real>) -> Self {
        Self::new(
            self.v00 * m.v00 + self.v01 * m.v01 + self.v02 * m.v02,
            self.v00 * m.v10 + self.v01 * m.v11 + self.v02 * m.v12,
            self.v00 * m.v20 + self.v01 * m.v21 + self.v02 * m.v22,
            self.v10 * m.v00 + self.v11 * m.v01 + self.v12 * m.v02,
            self.v10 * m.v10 + self.v11 * m.v11 + self.v12 * m.v12,
            self.v10 * m.v20 + self.v11 * m.v21 + self.v12 * m.v22,
            self.v20 * m.v00 + self.v21 * m.v01 + self.v22 * m.v02,
            self.v20 * m.v10 + self.v21 * m.v11 + self.v22 * m.v12,
            self.v20 * m.v20 + self.v21 * m.v21 + self.v22 * m.v22)
    }
}
impl Default for Matrix3x3<Real> {
    fn default() -> Self { Self::identity() }
}
impl<T: Copy + Add<Output = T>> AddAssign<Matrix3x3<T>> for Matrix3x3<T> {
    fn add_assign(&mut self, m: Matrix3x3<T>) {
        self.v00 = self.v00 + m.v00; self.v01 = self.v01 + m.v01; self.v02 = self.v02 + m.v02;
        self.v10 = self.v10 + m.v10; self.v11 = self.v11 + m.v11; self.v12 = self.v12 + m.v12;
        self.v20 = self.v20 + m.v20; self.v21 = self.v21 + m.v21; self.v22 = self.v22 + m.v22;
    }
}
impl<T: Copy + Sub<Output = T>> SubAssign<Matrix3x3<T>> for Matrix3x3<T> {
    fn sub_assign(&mut self, m: Matrix3x3<T>) {
        self.v00 = self.v00 - m.v00; self.v01 = self.v01 - m.v01; self.v02 = self.v02 - m.v02;
        self.v10 = self.v10 - m.v10; self.v11 = self.v11 - m.v11; self.v12 = self.v12 - m.v12;
        self.v20 = self.v20 - m.v20; self.v21 = self.v21 - m.v21; self.v22 = self.v22 - m.v22;
    }
}
impl<T: Copy + Mul<Output = T>> MulAssign<T> for Matrix3x3<T> {
    fn mul_assign(&mut self, s: T) {
        self.v00 = self.v00 * s; self.v01 = self.v01 * s; self.v02 = self.v02 * s;
        self.v10 = self.v10 * s; self.v11 = self.v11 * s; self.v12 = self.v12 * s;
        self.v20 = self.v20 * s; self.v21 = self.v21 * s; self.v22 = self.v22 * s;
    }
}
impl<T: Copy + Div<Output = T>> DivAssign<T> for Matrix3x3<T> {
    fn div_assign(&mut self, s: T) {
        self.v00 = self.v00 / s; self.v01 = self.v01 / s; self.v02 = self.v02 / s;
        self.v10 = self.v10 / s; self.v11 = self.v11 / s; self.v12 = self.v12 / s;
        self.v20 = self.v20 / s; self.v21 = self.v21 / s; self.v22 = self.v22 / s;
    }
}
impl<T: Copy + Add<Output = T> + AddAssign> Add<Matrix3x3<T>> for Matrix3x3<T> {
    type Output = Self;
    fn add(self, m: Self) -> Self { let mut r = self; r += m; r }
}
impl<T: Copy + Sub<Output = T> + SubAssign> Sub<Matrix3x3<T>> for Matrix3x3<T> {
    type Output = Self;
    fn sub(self, m: Self) -> Self { let mut r = self; r -= m; r }
}
impl<T: Copy + Add<Output = T> + Mul<Output = T>> Mul<Matrix3x3<T>> for Matrix3x3<T> {
    type Output = Self;
    fn mul(self, m: Self) -> Self {
        Self::new(
            self.v00 * m.v00 + self.v01 * m.v10 + self.v02 * m.v20,
            self.v00 * m.v01 + self.v01 * m.v11 + self.v02 * m.v21,
            self.v00 * m.v02 + self.v01 * m.v12 + self.v02 * m.v22,
            self.v10 * m.v00 + self.v11 * m.v10 + self.v12 * m.v20,
            self.v10 * m.v01 + self.v11 * m.v11 + self.v12 * m.v21,
            self.v10 * m.v02 + self.v11 * m.v12 + self.v12 * m.v22,
            self.v20 * m.v00 + self.v21 * m.v10 + self.v22 * m.v20,
            self.v20 * m.v01 + self.v21 * m.v11 + self.v22 * m.v21,
            self.v20 * m.v02 + self.v21 * m.v12 + self.v22 * m.v22)
    }
}
impl<T: Copy + Mul<Output = T> + MulAssign> Mul<T> for Matrix3x3<T> {
    type Output = Self;
    fn mul(self, s: T) -> Self { let mut r = self; r *= s; r }
}

/// Upstream crossProductMatrix(v).
pub fn cross_product_matrix(v: Vec3) -> Matrix3x3<Real> {
    Matrix3x3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}
/// Upstream outerProduct(a, b).
pub fn outer_product(a: Vec3, b: Vec3) -> Matrix3x3<Real> {
    Matrix3x3::new(a.x * b.x, a.x * b.y, a.x * b.z, a.y * b.x, a.y * b.y, a.y * b.z, a.z * b.x, a.z * b.y, a.z * b.z)
}
/// Upstream typedef Matrix3x3<Real> Matrix3x3f.
pub type Matrix3x3f = Matrix3x3<Real>;

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn basic_ops() {
        let id = Matrix3x3f::default();
        assert_eq!(id.determinant(), 1.0);
        let m = Matrix3x3f::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
        assert_eq!(m.trace(), 15.0);
        assert_eq!(m.at(1, 2), 6.0);
        assert_eq!(m.mul_vec(Vec3::new(1.0, 0.0, -1.0)), Vec3::new(-2.0, -2.0, -2.0));
        assert_eq!(m * id, m);
        let dmat = Matrix3x3f::from_diagonal(Vec3::new(2.0, 3.0, 4.0));
        let inv = dmat.inverse();
        let should = dmat * inv;
        assert!((should.v00 - 1.0).abs() < 1e-5 && should.v01.abs() < 1e-5, "{should:?}");
        let singular = Matrix3x3f::new(1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 0.0, 1.0);
        let mut out = Matrix3x3f::identity();
        assert!(!singular.get_inverse(&mut out));
        let mut tr = singular;
        tr.transpose();
        assert_eq!(tr.at(0, 1), 2.0);
        assert_eq!(Matrix3x3f::from_diagonal(Vec3::new(2.0, 3.0, 4.0)).trace(), 9.0);
        assert_eq!(cross_product_matrix(Vec3::new(0.0, 0.0, 1.0)).mul_vec(Vec3::new(1.0, 0.0, 0.0)), Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(outer_product(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)).at(0, 1), 1.0);
        assert_eq!(m.norm_inf(), 24.0);
        assert_eq!(m.norm_one(), 18.0);
        let eig = Matrix3x3f::from_diagonal(Vec3::new(2.0, 3.0, 4.0)).eigenvalues();
        let mut vals = [eig.x, eig.y, eig.z];
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((vals[0] - 2.0).abs() < 1e-3 && (vals[1] - 3.0).abs() < 1e-3 && (vals[2] - 4.0).abs() < 1e-3, "{vals:?}");
        let cols = Matrix3x3f::from_columns(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        assert_eq!(cols, id);
    }
}