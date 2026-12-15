//! Port of upstream source/shapes.h + shapes.cpp.
//! Rust: trait Shape (virtuals -> trait methods). Box shape is `BoxShape`
//! (upstream `Box` collides with std Box). generateMesh() and
//! collideMesh() are deferred to the mesh step (roadmap 14).
//! Faithful upstream bugs kept: BoxSDF "lines Z" branch tests
//! `p.z > p1.x` (not p1.z), and Slope::setAngleyz assigns mAnglexy.

use crate::general::{square, Error};
use crate::grid::{FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::levelset::levelset_new;
use crate::vectorbase::{dot, norm, norm_square, normalize, Real, Vec3, Vec3i, M_PI};

/// Upstream Shape::GridType.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ShapeType { TypeNone = 0, TypeBox = 1, TypeSphere = 2, TypeCylinder = 3, TypeSlope = 4 }
impl ShapeType { pub const fn as_i32(self) -> i32 { self as i32 } }

/// Upstream class Shape (base).
pub trait Shape {
    fn shape_type(&self) -> i32;
    fn is_inside(&self, pos: Vec3) -> bool { let _ = pos; false }
    fn is_inside_grid(&self, i: i32, j: i32, k: i32) -> bool { self.is_inside(Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5)) }
    fn get_center(&self) -> Vec3 { Vec3::ZERO }
    fn set_center(&mut self, _center: Vec3) {}
    fn get_extent(&self) -> Vec3 { Vec3::ZERO }
    fn generate_levelset(&self, phi: &mut RealGrid);
}

/// Upstream Shape::computeLevelset (size/is_3d from the solver upstream;
/// parameters here since shapes carry no solver reference).
pub fn compute_levelset(shape: &dyn Shape, size: Vec3i, is_3d: bool) -> RealGrid {
    let mut phi = levelset_new(size, is_3d);
    shape.generate_levelset(&mut phi);
    phi
}

/// Upstream ApplyShapeToGrid kernel (generic T).
pub fn apply_to_grid<T: Clone>(shape: &dyn Shape, grid: &mut Grid<T>, value: T, respect_flags: Option<&FlagGrid>) {
    let (sx, sy, sz, is3) = (grid.get_size_x(), grid.get_size_y(), grid.get_size_z(), grid.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if let Some(f) = respect_flags { if f.is_obstacle(i, j, k) { continue; } }
        if shape.is_inside_grid(i, j, k) { grid.set(i, j, k, value.clone()); }
    }
}
/// Upstream ApplyShapeToMACGrid kernel.
pub fn apply_to_grid_mac(shape: &dyn Shape, grid: &mut VecGrid, value: Vec3, respect_flags: Option<&FlagGrid>) {
    let (sx, sy, sz, is3) = (grid.get_size_x(), grid.get_size_y(), grid.get_size_z(), grid.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if let Some(f) = respect_flags { if f.is_obstacle(i, j, k) { continue; } }
        let cell = grid.get_mut(i, j, k);
        if shape.is_inside(Vec3::new(i as Real, j as Real + 0.5, k as Real + 0.5)) { cell.x = value.x; }
        if shape.is_inside(Vec3::new(i as Real + 0.5, j as Real, k as Real + 0.5)) { cell.y = value.y; }
        if shape.is_inside(Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real)) { cell.z = value.z; }
    }
}

/// Cell values scalable by a Real factor (ApplyShapeToGridSmooth).
pub trait SmoothValue: Clone { fn scale(self, f: Real) -> Self; }
impl SmoothValue for Real { fn scale(self, f: Real) -> Self { self * f } }
impl SmoothValue for i32 { fn scale(self, f: Real) -> Self { (self as Real * f) as i32 } }
impl SmoothValue for Vec3 { fn scale(self, f: Real) -> Self { self * f } }

/// Upstream ApplyShapeToGridSmooth kernel.
pub fn apply_to_grid_smooth<T: SmoothValue>(shape: &dyn Shape, grid: &mut Grid<T>, sigma: Real, shift: Real, value: T, respect_flags: Option<&FlagGrid>) {
    let mut phi = levelset_new(grid.get_size(), grid.is_3d());
    shape.generate_levelset(&mut phi);
    let (sx, sy, sz, is3) = (grid.get_size_x(), grid.get_size_y(), grid.get_size_z(), grid.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if let Some(f) = respect_flags { if f.is_obstacle(i, j, k) { continue; } }
        let p = phi.get(i, j, k) - shift;
        if p < -sigma {
            grid.set(i, j, k, value.clone());
        } else if p < sigma {
            let v = value.clone().scale(0.5 * (1.0 - p / sigma));
            grid.set(i, j, k, v);
        }
    }
}

/// Upstream NullShape.
pub struct NullShape;
impl Shape for NullShape {
    fn shape_type(&self) -> i32 { ShapeType::TypeNone.as_i32() }
    fn is_inside(&self, _pos: Vec3) -> bool { false }
    fn generate_levelset(&self, phi: &mut RealGrid) { grid_set_const_real(phi, 1000.0); }
}
pub fn grid_set_const_real(phi: &mut RealGrid, v: Real) { phi.set_const(v); }

/// Upstream Box shape.
#[derive(Debug, Clone, Copy)]
pub struct BoxShape { p0: Vec3, p1: Vec3 }
impl BoxShape {
    /// Upstream Box(parent, center, p0, p1, size) selection logic.
    pub fn new(center: Vec3, p0: Vec3, p1: Vec3, size: Vec3) -> Result<Self, Error> {
        if center.is_valid() && size.is_valid() {
            Ok(Self { p0: center - size, p1: center + size })
        } else if p0.is_valid() && p1.is_valid() {
            Ok(Self { p0, p1 })
        } else {
            Err(Error::new("Box: specify either p0,p1 or size,center"))
        }
    }
    pub fn from_p0_p1(p0: Vec3, p1: Vec3) -> Self { Self { p0, p1 } }
    pub fn from_center_size(center: Vec3, size: Vec3) -> Self { Self { p0: center - size, p1: center + size } }
    pub fn get_size(&self) -> Vec3 { self.p1 - self.p0 }
    pub fn get_p0(&self) -> Vec3 { self.p0 }
    pub fn get_p1(&self) -> Vec3 { self.p1 }
}
impl Shape for BoxShape {
    fn shape_type(&self) -> i32 { ShapeType::TypeBox.as_i32() }
    fn set_center(&mut self, center: Vec3) { let dh = 0.5 * (self.p1 - self.p0); self.p0 = center - dh; self.p1 = center + dh; }
    fn get_center(&self) -> Vec3 { 0.5 * (self.p1 + self.p0) }
    fn get_extent(&self) -> Vec3 { self.get_size() }
    fn is_inside(&self, pos: Vec3) -> bool {
        pos.x >= self.p0.x && pos.y >= self.p0.y && pos.z >= self.p0.z
            && pos.x <= self.p1.x && pos.y <= self.p1.y && pos.z <= self.p1.z
    }
    fn generate_levelset(&self, phi: &mut RealGrid) { box_sdf(phi, self.p0, self.p1); }
}
/// Upstream BoxSDF kernel (analytic box SDF; see module doc for kept bug).
pub fn box_sdf(phi: &mut RealGrid, p1: Vec3, p2: Vec3) {
    let (sx, sy, sz, is3) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let p = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5);
        let v = if p.x <= p2.x && p.x >= p1.x && p.y <= p2.y && p.y >= p1.y && p.z <= p2.z && p.z >= p1.z {
            let mx = (p.x - p2.x).max(p1.x - p.x);
            let my = (p.y - p2.y).max(p1.y - p.y);
            let mz = if is3 { (p.z - p2.z).max(p1.z - p.z) } else { mx };
            mx.max(my).max(mz)
        } else if p.y <= p2.y && p.y >= p1.y && p.z <= p2.z && p.z >= p1.z {
            (p.x - p2.x).max(p1.x - p.x)
        } else if p.x <= p2.x && p.x >= p1.x && p.z <= p2.z && p.z >= p1.z {
            (p.y - p2.y).max(p1.y - p.y)
        } else if p.x <= p2.x && p.x >= p1.x && p.y <= p2.y && p.y >= p1.y {
            (p.z - p2.z).max(p1.z - p.z)
        } else if p.x > p1.x && p.x < p2.x {
            let m1 = (square(p1.y - p.y) + square(p1.z - p.z)).sqrt();
            let m2 = (square(p2.y - p.y) + square(p1.z - p.z)).sqrt();
            let m3 = (square(p1.y - p.y) + square(p2.z - p.z)).sqrt();
            let m4 = (square(p2.y - p.y) + square(p2.z - p.z)).sqrt();
            m1.min(m2).min(m3).min(m4)
        } else if p.y > p1.y && p.y < p2.y {
            let m1 = (square(p1.x - p.x) + square(p1.z - p.z)).sqrt();
            let m2 = (square(p2.x - p.x) + square(p1.z - p.z)).sqrt();
            let m3 = (square(p1.x - p.x) + square(p2.z - p.z)).sqrt();
            let m4 = (square(p2.x - p.x) + square(p2.z - p.z)).sqrt();
            m1.min(m2).min(m3).min(m4)
        } else if p.z > p1.x && p.z < p2.z {
            // upstream bug: p1.x instead of p1.z — kept faithful
            let m1 = (square(p1.y - p.y) + square(p1.x - p.x)).sqrt();
            let m2 = (square(p2.y - p.y) + square(p1.x - p.x)).sqrt();
            let m3 = (square(p1.y - p.y) + square(p2.x - p.x)).sqrt();
            let m4 = (square(p2.y - p.y) + square(p2.x - p.x)).sqrt();
            m1.min(m2).min(m3).min(m4)
        } else {
            let mut m = norm(p - Vec3::new(p1.x, p1.y, p1.z));
            for c in [Vec3::new(p1.x, p1.y, p2.z), Vec3::new(p1.x, p2.y, p1.z), Vec3::new(p1.x, p2.y, p2.z),
                      Vec3::new(p2.x, p1.y, p1.z), Vec3::new(p2.x, p1.y, p2.z), Vec3::new(p2.x, p2.y, p1.z), Vec3::new(p2.x, p2.y, p2.z)] {
                m = m.min(norm(p - c));
            }
            m
        };
        phi.set(i, j, k, v);
    }
}

/// Upstream Sphere shape.
#[derive(Debug, Clone, Copy)]
pub struct SphereShape { center: Vec3, scale: Vec3, radius: Real }
impl SphereShape {
    pub fn new(center: Vec3, radius: Real, scale: Vec3) -> Self { Self { center, scale, radius } }
    pub fn new_unit(center: Vec3, radius: Real) -> Self { Self::new(center, radius, Vec3::splat(1.0)) }
    pub fn get_radius(&self) -> Real { self.radius }
}
impl Shape for SphereShape {
    fn shape_type(&self) -> i32 { ShapeType::TypeSphere.as_i32() }
    fn set_center(&mut self, center: Vec3) { self.center = center; }
    fn get_center(&self) -> Vec3 { self.center }
    fn get_extent(&self) -> Vec3 { Vec3::splat(2.0 * self.radius) }
    fn is_inside(&self, pos: Vec3) -> bool { norm_square((pos - self.center) / self.scale) <= self.radius * self.radius }
    fn generate_levelset(&self, phi: &mut RealGrid) {
        let (sx, sy, sz, is3) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d());
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            let p = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5);
            phi.set(i, j, k, norm((p - self.center) / self.scale) - self.radius);
        }
    }
}

/// Upstream Cylinder shape.
#[derive(Debug, Clone, Copy)]
pub struct CylinderShape { center: Vec3, z_dir: Vec3, radius: Real, z_len: Real }
impl CylinderShape {
    pub fn new(center: Vec3, radius: Real, z: Vec3) -> Self {
        let mut s = Self { center, z_dir: z, radius, z_len: 0.0 };
        s.z_len = normalize(&mut s.z_dir);
        s
    }
    pub fn set_radius(&mut self, r: Real) { self.radius = r; }
    pub fn set_z(&mut self, z: Vec3) { self.z_dir = z; self.z_len = normalize(&mut self.z_dir); }
    pub fn get_radius(&self) -> Real { self.radius }
    /// Upstream getZ(): mZ * mZDir (reconstructs the input vector).
    pub fn get_z(&self) -> Vec3 { self.z_dir * self.z_len }
}
impl Shape for CylinderShape {
    fn shape_type(&self) -> i32 { ShapeType::TypeCylinder.as_i32() }
    fn set_center(&mut self, center: Vec3) { self.center = center; }
    fn get_center(&self) -> Vec3 { self.center }
    fn get_extent(&self) -> Vec3 { Vec3::splat(2.0 * (square(self.z_len) + square(self.radius)).sqrt()) }
    fn is_inside(&self, pos: Vec3) -> bool {
        let z = dot(pos - self.center, self.z_dir);
        if z.abs() > self.z_len { return false; }
        let r2 = norm_square(pos - self.center) - square(z);
        r2 < square(self.radius)
    }
    fn generate_levelset(&self, phi: &mut RealGrid) {
        cylinder_sdf(phi, self.center, self.radius, self.z_dir, self.z_len);
    }
}
/// Upstream CylinderSDF kernel.
pub fn cylinder_sdf(phi: &mut RealGrid, center: Vec3, radius: Real, zaxis: Vec3, maxz: Real) {
    let (sx, sy, sz, is3) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let p = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5) - center;
        let z = dot(p, zaxis).abs();
        let r = (norm_square(p) - z * z).max(0.0).sqrt();
        let v = if z < maxz {
            if r < radius { (r - radius).max(z - maxz) } else { r - radius }
        } else if r < radius {
            (z - maxz).abs()
        } else {
            (square(z - maxz) + square(r - radius)).sqrt()
        };
        phi.set(i, j, k, v);
    }
}

/// Upstream Slope shape.
#[derive(Debug, Clone, Copy)]
pub struct SlopeShape { angle_xy: Real, angle_yz: Real, origin: Real, gs: Vec3 }
impl SlopeShape {
    pub fn new(angle_xy: Real, angle_yz: Real, origin: Real, gs: Vec3) -> Self { Self { angle_xy, angle_yz, origin, gs } }
    pub fn set_origin(&mut self, origin: Real) { self.origin = origin; }
    pub fn set_angle_xy(&mut self, v: Real) { self.angle_xy = v; }
    /// Upstream setAngleyz BUG: assigns mAnglexy (kept faithful).
    pub fn set_angle_yz(&mut self, v: Real) { self.angle_xy = v; }
    pub fn get_origin(&self) -> Real { self.origin }
    pub fn get_angle_xy(&self) -> Real { self.angle_xy }
    pub fn get_angle_yz(&self) -> Real { self.angle_yz }
    fn normal(&self) -> (Vec3, Real) {
        let alpha = -self.angle_xy * M_PI / 180.0;
        let beta = -self.angle_yz * M_PI / 180.0;
        let mut n = Vec3::new(alpha.sin() * beta.cos(), alpha.cos() * beta.cos(), beta.sin());
        normalize(&mut n);
        let fac = norm_square(n).sqrt(); // upstream recomputes after normalize()
        (n, fac)
    }
}
impl Shape for SlopeShape {
    fn shape_type(&self) -> i32 { ShapeType::TypeSlope.as_i32() }
    fn is_inside(&self, pos: Vec3) -> bool {
        let (n, fac) = self.normal();
        (dot(n, pos) - self.origin) / fac <= 0.0
    }
    fn generate_levelset(&self, phi: &mut RealGrid) {
        let (n, fac0) = self.normal();
        let fac = 1.0 / fac0;
        let (sx, sy, sz, is3) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d());
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            // upstream SlopeSDF uses integer indices (no +0.5)
            phi.set(i, j, k, (n.x * i as Real + n.y * j as Real + n.z * k as Real - self.origin) * fac);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    #[test] fn box_shape() {
        assert!(BoxShape::new(Vec3::INVALID, Vec3::INVALID, Vec3::INVALID, Vec3::INVALID).is_err());
        let b = BoxShape::from_center_size(Vec3::new(5.0, 5.0, 5.0), Vec3::new(1.0, 2.0, 1.0));
        assert_eq!(b.get_p0(), Vec3::new(4.0, 3.0, 4.0));
        assert_eq!(b.get_center(), Vec3::new(5.0, 5.0, 5.0));
        assert_eq!(b.get_extent(), Vec3::new(2.0, 4.0, 2.0));
        assert!(b.is_inside(Vec3::new(5.0, 5.0, 5.0)));
        assert!(!b.is_inside(Vec3::new(9.0, 5.0, 5.0)));
        assert!(b.shape_type() == ShapeType::TypeBox.as_i32());
        let mut phi = RealGrid::new(Vec3i::new(9, 9, 9), true);
        b.generate_levelset(&mut phi);
        assert!(phi[(4, 4, 4)] < 0.0, "{}", phi[(4, 4, 4)]);
        assert!(phi[(8, 8, 8)] > 0.0);
        assert!(phi[(4, 8, 4)] > 0.0);
    }
    #[test] fn sphere_cylinder_slope() {
        let s = SphereShape::new_unit(Vec3::new(4.5, 4.5, 4.5), 2.0);
        assert!(s.is_inside(Vec3::new(4.5, 4.5, 4.5)));
        assert!(!s.is_inside(Vec3::new(8.0, 4.5, 4.5)));
        let mut phi = RealGrid::new(Vec3i::new(9, 9, 9), true);
        s.generate_levelset(&mut phi);
        assert!((phi[(4, 4, 4)] + 2.0).abs() < 1e-6, "{}", phi[(4, 4, 4)]);
        let c = CylinderShape::new(Vec3::new(4.5, 4.5, 4.5), 1.5, Vec3::new(0.0, 0.0, 3.0));
        assert!((c.get_z().z - 3.0).abs() < 1e-6);
        assert!(c.is_inside(Vec3::new(4.5, 4.5, 6.0)));
        assert!(!c.is_inside(Vec3::new(4.5, 4.5, 8.0)));
        assert!(!c.is_inside(Vec3::new(7.0, 4.5, 4.5)));
        let mut phi2 = RealGrid::new(Vec3i::new(9, 9, 9), true);
        c.generate_levelset(&mut phi2);
        assert!(phi2[(4, 4, 4)] < 0.0);
        assert!(phi2[(4, 4, 8)] > 0.0);
        let mut sl = SlopeShape::new(0.0, 0.0, 2.0, Vec3::new(9.0, 9.0, 9.0));
        assert!(sl.is_inside(Vec3::new(0.0, 1.0, 0.0)));
        assert!(!sl.is_inside(Vec3::new(0.0, 3.0, 0.0)));
        let mut phi3 = RealGrid::new(Vec3i::new(9, 9, 9), true);
        sl.generate_levelset(&mut phi3);
        assert_eq!(phi3[(0, 0, 0)], -2.0);
        assert_eq!(phi3[(5, 5, 5)], 3.0);
        sl.set_angle_yz(30.0); // upstream bug: writes angle_xy
        assert_eq!(sl.get_angle_xy(), 30.0);
        assert_eq!(sl.get_angle_yz(), 0.0);
    }
    #[test] fn apply_and_null() {
        let n = NullShape;
        assert!(!n.is_inside(Vec3::ZERO));
        let mut phi = RealGrid::new(Vec3i::new(3, 3, 3), true);
        n.generate_levelset(&mut phi);
        assert!(phi.data().iter().all(|v| *v == 1000.0));
        let size = Vec3i::new(9, 9, 9);
        let b = BoxShape::from_p0_p1(Vec3::new(3.0, 3.0, 3.0), Vec3::new(6.0, 6.0, 6.0));
        let mut g = Grid::<i32>::new(size, true);
        apply_to_grid(&b, &mut g, 7, None);
        assert_eq!(g[(4, 4, 4)], 7);
        assert_eq!(g[(0, 0, 0)], 0);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY);
        flags.set(4, 4, 4, TYPE_OBSTACLE);
        let mut g2 = Grid::<i32>::new(size, true);
        apply_to_grid(&b, &mut g2, 9, Some(&flags));
        assert_eq!(g2[(4, 4, 4)], 0); // respected obstacle
        let mut rg = RealGrid::new(size, true);
        apply_to_grid_smooth(&b, &mut rg, 1.0, 0.0, 4.0, None);
        assert!((rg[(4, 4, 4)] - 4.0).abs() < 1e-6, "{}", rg[(4, 4, 4)]);
        let mut mac = crate::grid::Grid::<Vec3>::mac_new(size, true);
        apply_to_grid_mac(&b, &mut mac, Vec3::new(1.0, 2.0, 3.0), None);
        assert_eq!(mac[(4, 4, 4)], Vec3::new(1.0, 2.0, 3.0));
        let phi2 = compute_levelset(&b, size, true);
        assert_eq!(phi2.get_grid_type(), 17);
        assert!(phi2[(4, 4, 4)] < 0.0);
    }
}