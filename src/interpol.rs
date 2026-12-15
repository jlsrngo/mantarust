//! Port of upstream source/util/interpol.h + interpolHigh.h.
//! Pulled forward out of roadmap step 17 because grid/MAC interpolation
//! depends on it. Grid values live at (i+0.5, j+0.5, k+0.5); MAC x-values
//! at (i, j+0.5, k+0.5) etc. (upstream file comments).
//! Template <int c> interpolComponent -> runtime component index.
//! Note: upstream checkIndexInterpol uses idx > total (not >=) — kept.

use crate::general::{Error, IndexInt};
use crate::vectorbase::{get_normalized, Real, Vec3, Vec3i};

/// Upstream fdTangent.
pub fn fd_tangent(p0: Vec3, p1: Vec3, p2: Vec3) -> Vec3 { 0.5 * (get_normalized(p2 - p1) + get_normalized(p1 - p0)) }
/// Upstream crTangent.
pub fn cr_tangent(p0: Vec3, _p1: Vec3, p2: Vec3) -> Vec3 { 0.5 * (p2 - p0) }
/// Upstream hermiteSpline.
pub fn hermite_spline(p0: Vec3, p1: Vec3, m0: Vec3, m1: Vec3, t: Real) -> Vec3 {
    let t2 = t * t; let t3 = t2 * t;
    (2.0 * t3 - 3.0 * t2 + 1.0) * p0 + (t3 - 2.0 * t2 + t) * m0 + (-2.0 * t3 + 3.0 * t2) * p1 + (t3 - t2) * m1
}

/// Upstream checkIndexInterpol (keeps the upstream > bound).
pub fn check_index_interpol(size: Vec3i, idx: IndexInt) -> Result<(), Error> {
    if idx < 0 || idx > size.x as IndexInt * size.y as IndexInt * size.z as IndexInt {
        return Err(Error::new(format!("Grid interpol dim {} : index {} out of bound ", size, idx)));
    }
    Ok(())
}

/// Cells usable with trilinear ops: scalar multiply + add (Real, Vec3).
pub trait InterpCell: Copy + Default {
    fn mul_real(self, r: Real) -> Self;
    fn add_cell(self, o: Self) -> Self;
}
impl InterpCell for Real {
    fn mul_real(self, r: Real) -> Self { self * r }
    fn add_cell(self, o: Self) -> Self { self + o }
}
impl InterpCell for Vec3 {
    fn mul_real(self, r: Real) -> Self { self * r }
    fn add_cell(self, o: Self) -> Self { self + o }
}

/// Upstream BUILD_INDEX macro, as a computed struct.
#[derive(Debug, Clone, Copy)]
pub struct BuildIndex { pub xi: i32, pub yi: i32, pub zi: i32, pub s0: Real, pub s1: Real, pub t0: Real, pub t1: Real, pub f0: Real, pub f1: Real }
pub fn build_index(size: Vec3i, pos: Vec3) -> BuildIndex {
    let (px, py, pz) = (pos.x - 0.5, pos.y - 0.5, pos.z - 0.5);
    let (mut xi, mut yi, mut zi) = (px as i32, py as i32, pz as i32);
    let (mut s1, mut t1, mut f1) = (px - xi as Real, py - yi as Real, pz - zi as Real);
    let (mut s0, mut t0, mut f0) = (1.0 - s1, 1.0 - t1, 1.0 - f1);
    if px < 0.0 { xi = 0; s0 = 1.0; s1 = 0.0; }
    if py < 0.0 { yi = 0; t0 = 1.0; t1 = 0.0; }
    if pz < 0.0 { zi = 0; f0 = 1.0; f1 = 0.0; }
    if xi >= size.x - 1 { xi = size.x - 2; s0 = 0.0; s1 = 1.0; }
    if yi >= size.y - 1 { yi = size.y - 2; t0 = 0.0; t1 = 1.0; }
    if size.z > 1 && zi >= size.z - 1 { zi = size.z - 2; f0 = 0.0; f1 = 1.0; }
    BuildIndex { xi, yi, zi, s0, s1, t0, t1, f0, f1 }
}
fn idx_of(b: &BuildIndex, size: Vec3i, z: i32) -> IndexInt {
    b.xi as IndexInt + size.x as IndexInt * b.yi as IndexInt + z as IndexInt * b.zi as IndexInt
}

/// Upstream interpol<T> (trilinear, cell-centered).
pub fn interpol<T: InterpCell>(data: &[T], size: Vec3i, z: i32, pos: Vec3) -> T {
    let b = build_index(size, pos);
    let (x, y) = (1i64, size.x as i64);
    let idx = idx_of(&b, size, z);
    let g = |off: i64| data[(idx + off) as usize];
    let m = |a: T, bb: T, w0: Real, w1: Real| a.mul_real(w0).add_cell(bb.mul_real(w1));
    m(m(g(0), g(y), b.t0, b.t1), m(g(x), g(x + y), b.t0, b.t1), b.s0, b.s1).mul_real(b.f0)
        .add_cell(m(m(g(z as i64), g(y + z as i64), b.t0, b.t1), m(g(x + z as i64), g(x + y + z as i64), b.t0, b.t1), b.s0, b.s1).mul_real(b.f1))
}

/// Upstream interpolComponent<c> (runtime c here).
pub fn interpol_component(data: &[Vec3], size: Vec3i, z: i32, pos: Vec3, c: usize) -> Real {
    let b = build_index(size, pos);
    let (x, y) = (1i64, size.x as i64);
    let idx = idx_of(&b, size, z);
    let g = |off: i64| data[(idx + off) as usize][c];
    ((g(0) * b.t0 + g(y) * b.t1) * b.s0 + (g(x) * b.t0 + g(x + y) * b.t1) * b.s1) * b.f0
        + ((g(z as i64) * b.t0 + g(y + z as i64) * b.t1) * b.s0 + (g(x + z as i64) * b.t0 + g(x + y + z as i64) * b.t1) * b.s1) * b.f1
}

/// Upstream setInterpol (splat value into 8 corners, accumulate weights).
pub fn set_interpol<T: InterpCell>(data: &mut [T], size: Vec3i, z: i32, pos: Vec3, v: T, sum_buffer: &mut [Real]) {
    let b = build_index(size, pos);
    let (x, y) = (1i64, size.x as i64);
    let idx = idx_of(&b, size, z);
    let zl = z as i64;
    let w = |t: Real, s: Real, f: Real| t * s * f;
    let (w0, wx, wy, wxy) = (w(b.t0, b.s0, b.f0), w(b.t0, b.s1, b.f0), w(b.t1, b.s0, b.f0), w(b.t1, b.s1, b.f0));
    let (wz, wxz, wyz, wxyz) = (w(b.t0, b.s0, b.f1), w(b.t0, b.s1, b.f1), w(b.t1, b.s0, b.f1), w(b.t1, b.s1, b.f1));
    for (off, weight) in [(zl, wz), (x + zl, wxz), (y + zl, wyz), (x + y + zl, wxyz), (0, w0), (x, wx), (y, wy), (x + y, wxy)] {
        let i = (idx + off) as usize;
        sum_buffer[i] += weight;
        data[i] = data[i].add_cell(v.mul_real(weight));
    }
}

/// Shifted (MAC-node) coordinates alongside the centered ones (BUILD_INDEX_SHIFT).
pub struct BuildIndexShift { pub b: BuildIndex, pub s_xi: i32, pub s_yi: i32, pub s_zi: i32, pub s_s0: Real, pub s_s1: Real, pub s_t0: Real, pub s_t1: Real, pub s_f0: Real, pub s_f1: Real }
pub fn build_index_shift(size: Vec3i, pos: Vec3) -> BuildIndexShift {
    let b = build_index(size, pos);
    let (mut s_xi, mut s_yi, mut s_zi) = (pos.x as i32, pos.y as i32, pos.z as i32);
    let (mut s_s1, mut s_t1, mut s_f1) = (pos.x - s_xi as Real, pos.y - s_yi as Real, pos.z - s_zi as Real);
    let (mut s_s0, mut s_t0, mut s_f0) = (1.0 - s_s1, 1.0 - s_t1, 1.0 - s_f1);
    if pos.x < 0.0 { s_xi = 0; s_s0 = 1.0; s_s1 = 0.0; }
    if pos.y < 0.0 { s_yi = 0; s_t0 = 1.0; s_t1 = 0.0; }
    if pos.z < 0.0 { s_zi = 0; s_f0 = 1.0; s_f1 = 0.0; }
    if s_xi >= size.x - 1 { s_xi = size.x - 2; s_s0 = 0.0; s_s1 = 1.0; }
    if s_yi >= size.y - 1 { s_yi = size.y - 2; s_t0 = 0.0; s_t1 = 1.0; }
    if size.z > 1 && s_zi >= size.z - 1 { s_zi = size.z - 2; s_f0 = 0.0; s_f1 = 1.0; }
    BuildIndexShift { b, s_xi, s_yi, s_zi, s_s0, s_s1, s_t0, s_t1, s_f0, s_f1 }
}

/// Upstream interpolMAC.
pub fn interpol_mac(data: &[Vec3], size: Vec3i, z: i32, pos: Vec3) -> Vec3 {
    let s = build_index_shift(size, pos);
    let b = &s.b;
    let (x, y, zl) = (1i64, size.x as i64, z as i64);
    let base = |i: i32, j: i32, k: i32| ((k * size.y + j) * size.x + i) as i64;
    let mut ret = Vec3::ZERO;
    {   // X: shifted in x, centered in y/z
        let r = |off: i64| data[(base(s.s_xi, b.yi, b.zi) + off) as usize].x;
        ret.x = b.f0 * ((r(0) * b.t0 + r(y) * b.t1) * s.s_s0 + (r(x) * b.t0 + r(x + y) * b.t1) * s.s_s1)
              + b.f1 * ((r(zl) * b.t0 + r(zl + y) * b.t1) * s.s_s0 + (r(x + zl) * b.t0 + r(x + y + zl) * b.t1) * s.s_s1);
    }
    {   // Y: centered x/z, shifted y
        let r = |off: i64| data[(base(b.xi, s.s_yi, b.zi) + off) as usize].y;
        ret.y = b.f0 * ((r(0) * s.s_t0 + r(y) * s.s_t1) * b.s0 + (r(x) * s.s_t0 + r(x + y) * s.s_t1) * b.s1)
              + b.f1 * ((r(zl) * s.s_t0 + r(zl + y) * s.s_t1) * b.s0 + (r(x + zl) * s.s_t0 + r(x + y + zl) * s.s_t1) * b.s1);
    }
    {   // Z: centered x/y, shifted z
        let r = |off: i64| data[(base(b.xi, b.yi, s.s_zi) + off) as usize].z;
        ret.z = s.s_f0 * ((r(0) * b.t0 + r(y) * b.t1) * b.s0 + (r(x) * b.t0 + r(x + y) * b.t1) * b.s1)
              + s.s_f1 * ((r(zl) * b.t0 + r(zl + y) * b.t1) * b.s0 + (r(x + zl) * b.t0 + r(x + y + zl) * b.t1) * b.s1);
    }
    ret
}

/// Upstream setInterpolMAC.
pub fn set_interpol_mac(data: &mut [Vec3], size: Vec3i, z: i32, pos: Vec3, val: Vec3, sum_buffer: &mut [Vec3]) {
    let s = build_index_shift(size, pos);
    let b = &s.b;
    let (x, y, zl) = (1i64, size.x as i64, z as i64);
    let base = |i: i32, j: i32, k: i32| ((k * size.y + j) * size.x + i) as i64;
    let offsets = [zl, x + zl, y + zl, x + y + zl, 0, x, y, x + y];
    {   // X
        let idx = base(s.s_xi, b.yi, b.zi);
        let ws = [b.t0 * s.s_s0 * b.f1, b.t0 * s.s_s1 * b.f1, b.t1 * s.s_s0 * b.f1, b.t1 * s.s_s1 * b.f1,
                  b.t0 * s.s_s0 * b.f0, b.t0 * s.s_s1 * b.f0, b.t1 * s.s_s0 * b.f0, b.t1 * s.s_s1 * b.f0];
        for (off, w) in offsets.iter().zip(ws.iter()) {
            let i = (idx + off) as usize;
            sum_buffer[i].x += w; data[i].x += w * val.x;
        }
    }
    {   // Y
        let idx = base(b.xi, s.s_yi, b.zi);
        let ws = [s.s_t0 * b.s0 * b.f1, s.s_t0 * b.s1 * b.f1, s.s_t1 * b.s0 * b.f1, s.s_t1 * b.s1 * b.f1,
                  s.s_t0 * b.s0 * b.f0, s.s_t0 * b.s1 * b.f0, s.s_t1 * b.s0 * b.f0, s.s_t1 * b.s1 * b.f0];
        for (off, w) in offsets.iter().zip(ws.iter()) {
            let i = (idx + off) as usize;
            sum_buffer[i].y += w; data[i].y += w * val.y;
        }
    }
    {   // Z
        let idx = base(b.xi, b.yi, s.s_zi);
        let ws = [b.t0 * b.s0 * s.s_f1, b.t0 * b.s1 * s.s_f1, b.t1 * b.s0 * s.s_f1, b.t1 * b.s1 * s.s_f1,
                  b.t0 * b.s0 * s.s_f0, b.t0 * b.s1 * s.s_f0, b.t1 * b.s0 * s.s_f0, b.t1 * b.s1 * s.s_f0];
        for (off, w) in offsets.iter().zip(ws.iter()) {
            let i = (idx + off) as usize;
            sum_buffer[i].z += w; data[i].z += w * val.z;
        }
    }
}

// ---------------------------------------------------------------------------
// interpolHigh.h
// ---------------------------------------------------------------------------

/// Cells usable with cubicInterp: sub, scalar mul, add (Real, Vec3).
pub trait CubicCell: InterpCell {
    fn sub_cell(self, o: Self) -> Self;
}
impl CubicCell for Real { fn sub_cell(self, o: Self) -> Self { self - o } }
impl CubicCell for Vec3 { fn sub_cell(self, o: Self) -> Self { self - o } }

/// Upstream cubicInterp (Catmull-Rom/Hermite form; fixup guards disabled upstream).
pub fn cubic_interp<T: CubicCell>(interp: Real, points: &[T; 4]) -> T {
    let d0 = (points[2].sub_cell(points[0])).mul_real(0.5);
    let d1 = (points[3].sub_cell(points[1])).mul_real(0.5);
    let deltak = points[2].sub_cell(points[1]);
    let a0 = points[1];
    let a1 = d0;
    let a2 = deltak.mul_real(3.0).sub_cell(d0.mul_real(2.0)).sub_cell(d1);
    let a3 = deltak.mul_real(-2.0).add_cell(d0).add_cell(d1);
    let sq = interp * interp;
    let cu = sq * interp;
    a3.mul_real(cu).add_cell(a2.mul_real(sq)).add_cell(a1.mul_real(interp)).add_cell(a0)
}

/// Upstream interpolCubic2D (falls back to interpol near borders).
pub fn interpol_cubic_2d<T: CubicCell>(data: &[T], size: Vec3i, pos: Vec3) -> T {
    let (px, py) = (pos.x - 0.5, pos.y - 0.5);
    let (x1, y1) = (px as i32, py as i32);
    let (x0, x2, x3, y0, y2, y3) = (x1 - 1, x1 + 1, x1 + 2, y1 - 1, y1 + 1, y1 + 2);
    if x0 < 0 || y0 < 0 || x3 >= size.x || y3 >= size.y {
        return interpol(data, size, 0, pos);
    }
    let (xi_, yi_) = (px - x1 as Real, py - y1 as Real);
    let sx = size.x as i64;
    let row = |yy: i32| [data[(x0 as i64 + yy as i64 * sx) as usize], data[(x1 as i64 + yy as i64 * sx) as usize], data[(x2 as i64 + yy as i64 * sx) as usize], data[(x3 as i64 + yy as i64 * sx) as usize]];
    let finals = [cubic_interp(xi_, &row(y0)), cubic_interp(xi_, &row(y1)), cubic_interp(xi_, &row(y2)), cubic_interp(xi_, &row(y3))];
    cubic_interp(yi_, &finals)
}

/// Upstream interpolCubic (Z==0 -> 2D version).
pub fn interpol_cubic<T: CubicCell>(data: &[T], size: Vec3i, z: i32, pos: Vec3) -> T {
    if z == 0 { return interpol_cubic_2d(data, size, pos); }
    let (px, py, pz) = (pos.x - 0.5, pos.y - 0.5, pos.z - 0.5);
    let (x1, y1, z1) = (px as i32, py as i32, pz as i32);
    let (x0, x2, x3, y0, y2, y3, z0, z2, z3) = (x1 - 1, x1 + 1, x1 + 2, y1 - 1, y1 + 1, y1 + 2, z1 - 1, z1 + 1, z1 + 2);
    if x0 < 0 || y0 < 0 || z0 < 0 || x3 >= size.x || y3 >= size.y || z3 >= size.z {
        return interpol(data, size, z, pos);
    }
    let (xi_, yi_, zi_) = (px - x1 as Real, py - y1 as Real, pz - z1 as Real);
    let sx = size.x as i64;
    let slab = size.x as i64 * size.y as i64;
    let at = |xx: i32, yy: i32, zz: i32| data[(xx as i64 + yy as i64 * sx + zz as i64 * slab) as usize];
    let slice = |zz: i32| [cubic_interp(xi_, &[at(x0, y0, zz), at(x1, y0, zz), at(x2, y0, zz), at(x3, y0, zz)]),
                            cubic_interp(xi_, &[at(x0, y1, zz), at(x1, y1, zz), at(x2, y1, zz), at(x3, y1, zz)]),
                            cubic_interp(xi_, &[at(x0, y2, zz), at(x1, y2, zz), at(x2, y2, zz), at(x3, y2, zz)]),
                            cubic_interp(xi_, &[at(x0, y3, zz), at(x1, y3, zz), at(x2, y3, zz), at(x3, y3, zz)])];
    let finals = [cubic_interp(yi_, &slice(z0)), cubic_interp(yi_, &slice(z1)), cubic_interp(yi_, &slice(z2)), cubic_interp(yi_, &slice(z3))];
    cubic_interp(zi_, &finals)
}

/// Upstream interpolCubicMAC (warning-not-optimized upstream version).
pub fn interpol_cubic_mac(data: &[Vec3], size: Vec3i, z: i32, pos: Vec3) -> Vec3 {
    let vx = interpol_cubic::<Vec3>(data, size, z, pos + Vec3::new(0.5, 0.0, 0.0)).x;
    let vy = interpol_cubic::<Vec3>(data, size, z, pos + Vec3::new(0.0, 0.5, 0.0)).y;
    let vz = if z != 0 { interpol_cubic::<Vec3>(data, size, z, pos + Vec3::new(0.0, 0.0, 0.5)).z } else { 0.0 };
    Vec3::new(vx, vy, vz)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn lin_grid(sx: i32, sy: i32, sz: i32) -> Vec<Real> {
        let mut d = vec![0.0; (sx * sy * sz) as usize];
        for k in 0..sz { for j in 0..sy { for i in 0..sx { d[(i + sx * j + sx * sy * k) as usize] = i as Real + 10.0 * j as Real + 100.0 * k as Real; } } }
        d
    }
    #[test] fn trilinear_centered() {
        let size = Vec3i::new(4, 3, 2);
        let d = lin_grid(4, 3, 2);
        // pos (1.0,1.0,0.5): px=0.5 between i=0,1 -> x part 0.5; py=0.5 -> 5 ; pz=0 -> k=0
        let v = interpol(&d, size, 4 * 3, Vec3::new(1.0, 1.0, 0.5));
        assert!((v - 5.5).abs() < 1e-5, "{v}");
        // cell center of (2,1,0) is (2.5,1.5,0.5) -> exact cell value
        let v2 = interpol(&d, size, 12, Vec3::new(2.5, 1.5, 0.5));
        assert!((v2 - 12.0).abs() < 1e-5, "{v2}");
        // clamp far outside -> first cell
        let v3 = interpol(&d, size, 12, Vec3::new(-5.0, 0.5, 0.5));
        assert!((v3 - 0.0).abs() < 1e-5, "{v3}");
        // component access
        let vd: Vec<Vec3> = d.iter().map(|v| Vec3::new(*v, 2.0 * v, 3.0 * v)).collect();
        assert!((interpol_component(&vd, size, 12, Vec3::new(2.5, 1.5, 0.5), 1) - 24.0).abs() < 1e-4);
    }
    #[test] fn set_interpol_weights() {
        let size = Vec3i::new(4, 3, 2);
        let mut d = vec![0.0; 24];
        let mut sum = vec![0.0; 24];
        set_interpol(&mut d, size, 12, Vec3::new(0.5, 0.5, 0.5), 3.0f32, &mut sum);
        assert!((sum[0] - 1.0).abs() < 1e-6); assert!((d[0] - 3.0).abs() < 1e-6);
        let mut d2 = vec![0.0; 24]; let mut s2 = vec![0.0; 24];
        set_interpol(&mut d2, size, 12, Vec3::new(1.0, 1.0, 0.5), 2.0f32, &mut s2);
        let total: Real = s2.iter().sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
    }
    #[test] fn mac_interp() {
        let size = Vec3i::new(4, 3, 2);
        let constd = vec![Vec3::new(1.0, 2.0, 3.0); 24];
        let r = interpol_mac(&constd, size, 12, Vec3::new(1.3, 1.7, 0.4));
        assert!((r.x - 1.0).abs() < 1e-5 && (r.y - 2.0).abs() < 1e-5 && (r.z - 3.0).abs() < 1e-5, "{r}");
        // x-component linear in cell i: pos.x=1.5 -> between shifted nodes 1 and 2
        let mut lin = vec![Vec3::ZERO; 24];
        for k in 0..2 { for j in 0..3 { for i in 0..4 { lin[(i + 4 * j + 12 * k) as usize].x = i as Real; } } }
        let r2 = interpol_mac(&lin, size, 12, Vec3::new(1.5, 1.0, 0.5));
        assert!((r2.x - 1.5).abs() < 1e-5, "{r2}");
        // set + sum conservation
        let mut dd = vec![Vec3::ZERO; 24]; let mut ss = vec![Vec3::ZERO; 24];
        set_interpol_mac(&mut dd, size, 12, Vec3::new(1.5, 1.5, 0.5), Vec3::new(2.0, 2.0, 2.0), &mut ss);
        let tx: Real = ss.iter().map(|v| v.x).sum();
        assert!((tx - 1.0).abs() < 1e-5, "{tx}");
    }
    #[test] fn cubic_and_tangents() {
        assert!((cubic_interp(0.5f32, &[0.0, 1.0, 2.0, 3.0]) - 1.5).abs() < 1e-6);
        let size = Vec3i::new(6, 6, 6);
        let d = lin_grid(6, 6, 6);
        let v = interpol_cubic(&d, size, 36, Vec3::new(2.5, 1.5, 1.5));
        assert!((v - 112.0).abs() < 1e-4, "{v}");
        let cm = interpol_cubic_mac(&vec![Vec3::new(1.0, 2.0, 3.0); 216], size, 36, Vec3::new(2.0, 2.0, 2.0));
        assert!((cm.x - 1.0).abs() < 1e-4 && (cm.y - 2.0).abs() < 1e-4 && (cm.z - 3.0).abs() < 1e-4, "{cm}");
        let ct = cr_tangent(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(3.0, 0.0, 0.0));
        assert_eq!(ct, Vec3::new(1.5, 0.0, 0.0));
        let hs = hermite_spline(Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0), Vec3::ZERO, Vec3::ZERO, 0.5);
        assert!((hs.x - 1.0).abs() < 1e-6);
        let ft = fd_tangent(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0));
        assert!((ft.x - 1.0).abs() < 1e-6);
        assert!(check_index_interpol(size, 216).is_ok()); // upstream bound is >
        assert!(check_index_interpol(size, 217).is_err());
    }
}