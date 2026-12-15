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
pub trait Shape: std::any::Any {
    fn shape_type(&self) -> i32;
    fn as_any(&self) -> &dyn std::any::Any;
    fn is_inside(&self, pos: Vec3) -> bool { let _ = pos; false }
    fn is_inside_grid(&self, i: i32, j: i32, k: i32) -> bool { self.is_inside(Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5)) }
    fn get_center(&self) -> Vec3 { Vec3::ZERO }
    fn set_center(&mut self, _center: Vec3) {}
    fn get_extent(&self) -> Vec3 { Vec3::ZERO }
    fn generate_levelset(&self, phi: &mut RealGrid);
    fn generate_mesh(&self, _mesh: &mut Mesh) -> Result<(), Error> { Ok(()) }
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
    fn as_any(&self) -> &dyn std::any::Any { self }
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
    fn as_any(&self) -> &dyn std::any::Any { self }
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
    fn as_any(&self) -> &dyn std::any::Any { self }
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
    fn as_any(&self) -> &dyn std::any::Any { self }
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
    fn as_any(&self) -> &dyn std::any::Any { self }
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

// ---------------------------------------------------------------------------
// generateMesh + collideMesh (upstream shapes.cpp mesh generation).
// Slope::generateMesh keeps the upstream absolute triangle indices
// (0,1,2)/(2,3,0) even when appending to a non-empty mesh (upstream bug).
// ---------------------------------------------------------------------------

use crate::mesh::{Mesh, Node, Triangle, NF_COLLIDE, NF_MARKED};
use crate::vectorbase::{cross, get_orthogonal_vector};

fn rebuild_range(mesh: &mut Mesh, oldtri: i32) -> Result<(), Error> {
    mesh.rebuild_corners(oldtri, -1)?;
    mesh.rebuild_lookup(oldtri, -1);
    Ok(())
}

impl BoxShape {
    pub fn generate_mesh(&self, mesh: &mut Mesh) -> Result<(), Error> {
        const QUADIDX: [i32; 24] = [0, 4, 6, 2, 3, 7, 5, 1, 0, 1, 5, 4, 6, 7, 3, 2, 0, 2, 3, 1, 5, 7, 6, 4];
        let nodebase = mesh.num_nodes();
        let oldtri = mesh.num_tris();
        for i in 0..8 {
            let mut p = self.p0;
            if i & 1 != 0 { p.x = self.p1.x; }
            if i & 2 != 0 { p.y = self.p1.y; }
            if i & 4 != 0 { p.z = self.p1.z; }
            mesh.add_node(Node::new(p));
        }
        for i in 0..6 {
            let q = |j: usize| nodebase + QUADIDX[i * 4 + j];
            mesh.add_tri(Triangle::new(q(0), q(1), q(3)));
            mesh.add_tri(Triangle::new(q(1), q(2), q(3)));
        }
        rebuild_range(mesh, oldtri)
    }
}

impl SphereShape {
    pub fn generate_mesh(&self, mesh: &mut Mesh) -> Result<(), Error> {
        #[derive(Clone, Copy)]
        struct Stri { t: [Vec3; 3], idx: [i32; 3] }
        let oldtri = mesh.num_tris();
        let d = (0.5f32).sqrt();
        let p = [Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, -1.0, 0.0), Vec3::new(-d, 0.0, -d),
                 Vec3::new(d, 0.0, -d), Vec3::new(d, 0.0, d), Vec3::new(-d, 0.0, d)];
        let mut tris: Vec<Stri> = vec![
            Stri { t: [p[0], p[4], p[3]], idx: [0; 3] }, Stri { t: [p[0], p[5], p[4]], idx: [0; 3] },
            Stri { t: [p[0], p[2], p[5]], idx: [0; 3] }, Stri { t: [p[0], p[3], p[2]], idx: [0; 3] },
            Stri { t: [p[1], p[3], p[4]], idx: [0; 3] }, Stri { t: [p[1], p[4], p[5]], idx: [0; 3] },
            Stri { t: [p[1], p[5], p[2]], idx: [0; 3] }, Stri { t: [p[1], p[2], p[3]], idx: [0; 3] },
        ];
        for _ in 0..3 {
            let ntold = tris.len();
            for i in 0..ntold {
                let (t0, t1, t2) = (tris[i].t[0], tris[i].t[1], tris[i].t[2]);
                let (mut pa, mut pb, mut pc) = (0.5 * (t0 + t1), 0.5 * (t1 + t2), 0.5 * (t2 + t0));
                normalize(&mut pa); normalize(&mut pb); normalize(&mut pc);
                tris.push(Stri { t: [t0, pa, pc], idx: [0; 3] });
                tris.push(Stri { t: [pa, t1, pb], idx: [0; 3] });
                tris.push(Stri { t: [pb, t2, pc], idx: [0; 3] });
                tris[i].t = [pa, pb, pc];
            }
        }
        let mut nodes: Vec<Vec3> = Vec::new();
        for i in 0..tris.len() {
            for t in 0..3 {
                let pt = self.center + tris[i].t[t] * self.radius * self.scale;
                let mut idx = nodes.len() as i32;
                for (j, nd) in nodes.iter().enumerate() {
                    if pt == *nd { idx = j as i32; break; }
                }
                if idx == nodes.len() as i32 { nodes.push(pt); }
                tris[i].idx[t] = idx;
            }
        }
        let ni = mesh.num_nodes();
        for nd in &nodes { mesh.add_node(Node::new(*nd)); }
        for tr in &tris { mesh.add_tri(Triangle::new(tr.idx[0] + ni, tr.idx[1] + ni, tr.idx[2] + ni)); }
        rebuild_range(mesh, oldtri)
    }
}

impl CylinderShape {
    pub fn generate_mesh(&self, mesh: &mut Mesh) -> Result<(), Error> {
        let x = get_orthogonal_vector(self.z_dir) * self.radius;
        let y = cross(x, self.z_dir);
        let z = self.z_dir * self.z_len;
        let oldtri = mesh.num_tris();
        let nn = 20;
        let base = mesh.num_nodes();
        for i in 0..nn {
            let phi = 2.0 * M_PI * i as Real / nn as Real;
            let r = x * phi.cos() + y * phi.sin() + self.center;
            mesh.add_node(Node::new(r + z));
            mesh.add_node(Node::new(r - z));
        }
        mesh.add_node(Node::new(self.center + z));
        mesh.add_node(Node::new(self.center - z));
        for i in 0..nn {
            let cur = base + 2 * i;
            let next = base + 2 * ((i + 1) % nn);
            mesh.add_tri(Triangle::new(cur, next, cur + 1));
            mesh.add_tri(Triangle::new(next, next + 1, cur + 1));
            mesh.add_tri(Triangle::new(cur, base + 2 * nn, next));
            mesh.add_tri(Triangle::new(cur + 1, next + 1, base + 2 * nn + 1));
        }
        rebuild_range(mesh, oldtri)
    }
}

impl SlopeShape {
    pub fn generate_mesh(&self, mesh: &mut Mesh) -> Result<(), Error> {
        let oldtri = mesh.num_tris();
        mesh.add_node(Node::new(Vec3::new(0.0, self.origin, 0.0)));
        let dy1 = self.gs.z * self.angle_yz.tan();
        mesh.add_node(Node::new(Vec3::new(0.0, self.origin - dy1, self.gs.z)));
        let dy2 = self.gs.x * self.angle_xy.tan();
        mesh.add_node(Node::new(Vec3::new(self.gs.x, self.origin - dy1 - dy2, self.gs.z)));
        mesh.add_node(Node::new(Vec3::new(self.gs.x, self.origin - dy2, 0.0)));
        mesh.add_tri(Triangle::new(0, 1, 2));
        mesh.add_tri(Triangle::new(2, 3, 0));
        rebuild_range(mesh, oldtri)
    }
}

/// Upstream Shape::collideMesh(mesh) (margin 0.2, 10 iterations).
pub fn collide_mesh(shape: &dyn Shape, mesh: &mut Mesh, grid_size: Vec3i, is_3d: bool) {
    let margin = 0.2f32;
    let mut phi = RealGrid::new(grid_size, is_3d);
    let mut grad = crate::grid::VecGrid::new(grid_size, is_3d);
    shape.generate_levelset(&mut phi);
    crate::commonkernels::gradient_op(&mut grad, &phi);
    for ni in 0..mesh.nodes.len() {
        mesh.nodes[ni].flags &= !(NF_COLLIDE | NF_MARKED);
        let mut p = mesh.nodes[ni].pos;
        if !phi.is_in_bounds_vec3(p, 1) { continue; }
        for _ in 0..10 {
            let dist = phi.get_interpolated(p);
            if dist < margin {
                let mut n = grad.get_interpolated(p);
                normalize(&mut n);
                p += (margin - dist) * n;
                mesh.nodes[ni].flags |= NF_COLLIDE | NF_MARKED;
            } else { break; }
        }
        mesh.nodes[ni].pos = p;
    }
}

/// Upstream Mesh::fromShape(shape, append=false).
pub fn mesh_from_shape(shape: &(dyn Shape + 'static), mesh: &mut Mesh, append: bool) -> Result<(), Error> {
    if !append { mesh.clear(); }
    if let Some(s) = shape.as_any().downcast_ref::<BoxShape>() { return s.generate_mesh(mesh); }
    if let Some(s) = shape.as_any().downcast_ref::<SphereShape>() { return s.generate_mesh(mesh); }
    if let Some(s) = shape.as_any().downcast_ref::<CylinderShape>() { return s.generate_mesh(mesh); }
    if let Some(s) = shape.as_any().downcast_ref::<SlopeShape>() { return s.generate_mesh(mesh); }
    Ok(())
}

#[cfg(test)]
mod gen_mesh_tests {
    use super::*;
    #[test] fn box_mesh() {
        let b = BoxShape::from_p0_p1(Vec3::new(3.0, 3.0, 3.0), Vec3::new(5.0, 7.0, 5.0));
        let mut m = Mesh::new();
        b.generate_mesh(&mut m).unwrap();
        assert_eq!(m.num_nodes(), 8);
        assert_eq!(m.num_tris(), 12);
        let (vol, _) = m.compute_center_of_mass();
        assert!((vol.abs() - 16.0).abs() < 1e-4, "{vol}");
        m.sanity_check(true, None, None).unwrap();
    }
    #[test] fn sphere_mesh() {
        let s = SphereShape::new_unit(Vec3::new(4.5, 4.5, 4.5), 2.0);
        let mut m = Mesh::new();
        s.generate_mesh(&mut m).unwrap();
        assert_eq!(m.num_tris(), 512);
        for n in &m.nodes {
            let d = (n.pos - Vec3::new(4.5, 4.5, 4.5)).length();
            assert!((d - 2.0).abs() < 1e-4, "{d} at {:?}", n.pos);
        }
        m.sanity_check(true, None, None).unwrap();
    }
    #[test] fn cylinder_mesh() {
        let c = CylinderShape::new(Vec3::new(4.5, 4.5, 4.5), 1.5, Vec3::new(0.0, 0.0, 3.0));
        let mut m = Mesh::new();
        c.generate_mesh(&mut m).unwrap();
        assert_eq!(m.num_nodes(), 42);
        assert_eq!(m.num_tris(), 80);
        m.sanity_check(true, None, None).unwrap();
    }
    #[test] fn slope_mesh_open() {
        let sl = SlopeShape::new(0.0, 0.0, 2.0, Vec3::new(9.0, 9.0, 9.0));
        let mut m = Mesh::new();
        let r = sl.generate_mesh(&mut m);
        assert!(r.is_err()); // open quad: rebuildCorners has no opposites (upstream errMsg path)
        assert_eq!(m.num_nodes(), 4);
        assert_eq!(m.num_tris(), 2);
    }
    #[test] fn collide_and_from_shape() {
        let b = BoxShape::from_p0_p1(Vec3::new(3.0, 3.0, 3.0), Vec3::new(6.0, 6.0, 6.0));
        let mut m = Mesh::new();
        m.add_node(Node::new(Vec3::new(3.2, 4.5, 4.5)));
        collide_mesh(&b, &mut m, Vec3i::new(9, 9, 9), true);
        assert!(m.node(0).flags & NF_COLLIDE != 0);
        assert!(m.node(0).pos.x < 3.2, "{:?}", m.node(0).pos); // pushed outward through min-x face
        let mut m2 = Mesh::new();
        mesh_from_shape(&b, &mut m2, false).unwrap();
        assert_eq!(m2.num_nodes(), 8);
        mesh_from_shape(&b, &mut m2, true).unwrap();
        assert_eq!(m2.num_nodes(), 16);
    }
}
trait LenChk { fn length(&self) -> Real; }
impl LenChk for Vec3 { fn length(&self) -> Real { crate::vectorbase::norm(*self) } }#[cfg(test)]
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