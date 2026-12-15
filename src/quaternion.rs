//! Port of upstream source/util/quaternion.h.

use crate::vectorbase::{Real, Vec3};
use std::ops::{Mul, MulAssign};

/// Upstream class Quaternion (x,y,z imaginary; w real). Default is zero.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Quaternion {
    pub x: Real,
    pub y: Real,
    pub z: Real,
    pub w: Real,
}
impl Quaternion {
    pub fn new(x: Real, y: Real, z: Real, w: Real) -> Self { Self { x, y, z, w } }
    pub fn from_imag_w(i: Vec3, r: Real) -> Self { Self { x: i.x, y: i.y, z: i.z, w: r } }
    pub fn inverse(&self) -> Self {
        let mag = 1.0 / (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w);
        Self::new(-self.x * mag, -self.y * mag, -self.z * mag, self.w * mag)
    }
    pub fn imag(&self) -> Vec3 { Vec3::new(self.x, self.y, self.z) }
}
impl MulAssign<Real> for Quaternion {
    fn mul_assign(&mut self, a: Real) {
        self.x *= a; self.y *= a; self.z *= a; self.w *= a;
    }
}
/// Upstream operator*(Quaternion, Quaternion) (literal upstream formula).
impl Mul<Quaternion> for Quaternion {
    type Output = Quaternion;
    fn mul(self, q2: Self) -> Self {
        let q1 = self;
        Quaternion::new(
            q2.w * q1.x + q2.x * q1.w + q2.y * q1.z - q2.z * q1.y,
            q2.w * q1.y + q2.y * q1.w + q2.z * q1.x - q2.x * q1.z,
            q2.w * q1.z + q2.z * q1.w + q2.x * q1.y - q2.y * q1.x,
            q2.w * q1.w - q2.x * q1.x - q2.y * q1.y - q2.z * q1.z)
    }
}
impl Mul<Real> for Quaternion {
    type Output = Quaternion;
    fn mul(self, a: Real) -> Self { Quaternion::new(self.x * a, self.y * a, self.z * a, self.w * a) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn ops() {
        let q = Quaternion::new(1.0, 2.0, 3.0, 4.0);
        assert_eq!(q.imag(), Vec3::new(1.0, 2.0, 3.0));
        let inv = q.inverse() * q;
        // upstream multiply order: inverse()*q components per formula q2=q, q1=inv
        assert!((inv.w - 1.0).abs() < 1e-5, "{inv:?}");
        assert!(inv.x.abs() < 1e-5 && inv.y.abs() < 1e-5 && inv.z.abs() < 1e-5, "{inv:?}");
        let mut s = q;
        s *= 2.0;
        assert_eq!(s, q * 2.0);
        assert_eq!(Quaternion::default(), Quaternion::new(0.0, 0.0, 0.0, 0.0));
        assert_eq!(Quaternion::from_imag_w(Vec3::new(1.0, 2.0, 3.0), 4.0), q);
    }
}