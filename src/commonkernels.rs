//! Port of upstream source/commonkernels.h (common grid kernels).
//! Sequential Rust loops replace the KERNEL macros (bnd=1 kernels run on
//! the interior only, exactly as upstream). mex converters keep the
//! upstream 3-plane layout [x plane | y plane | z plane] over f64 slices.

use crate::grid::{FlagGrid, RealGrid, VecGrid};
use crate::kernel;
use crate::vectorbase::{norm, Real, Vec3, Vec3i, VECTOR_EPSILON};

macro_rules! dims {
    ($g:expr) => { ($g.get_size_x(), $g.get_size_y(), $g.get_size_z(), $g.is_3d()) };
}

/// Upstream InvertCheckFluid.
pub fn invert_check_fluid(flags: &FlagGrid, grid: &mut RealGrid) {
    for idx in 0..grid.len() {
        if flags.is_fluid_idx(idx as crate::general::IndexInt) && grid[idx] > 0.0 {
            grid[idx] = 1.0 / grid[idx];
        }
    }
}

/// Upstream GridSumSqr (f64 accumulation of squared values).
pub fn grid_sum_sqr(grid: &RealGrid) -> f64 {
    grid.data().iter().map(|v| (*v as f64) * (*v as f64)).sum()
}

/// Upstream CurlOp (bnd=1).
pub fn curl_op(grid: &VecGrid, dst: &mut VecGrid) {
    let (sx, sy, sz, is3) = dims!(grid);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let mut v = Vec3::new(0.0, 0.0, 0.5 * ((grid.get(i + 1, j, k).y - grid.get(i - 1, j, k).y) - (grid.get(i, j + 1, k).x - grid.get(i, j - 1, k).x)));
        if is3 {
            v.x = 0.5 * ((grid.get(i, j + 1, k).z - grid.get(i, j - 1, k).z) - (grid.get(i, j, k + 1).y - grid.get(i, j, k - 1).y));
            v.y = 0.5 * ((grid.get(i, j, k + 1).x - grid.get(i, j, k - 1).x) - (grid.get(i + 1, j, k).z - grid.get(i - 1, j, k).z));
        }
        dst.set(i, j, k, v);
    }
}

/// Upstream DivergenceOpMAC (bnd=1).
pub fn divergence_op_mac(div: &mut RealGrid, grid: &VecGrid) {
    let (sx, sy, sz, is3) = dims!(grid);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let c = grid.get(i, j, k);
        let mut del = Vec3::new(grid.get(i + 1, j, k).x, grid.get(i, j + 1, k).y, 0.0) - *c;
        if is3 { del.z += grid.get(i, j, k + 1).z; } else { del.z = 0.0; }
        div.set(i, j, k, del.x + del.y + del.z);
    }
}

/// Upstream GradientOpMAC (bnd=1).
pub fn gradient_op_mac(gradient: &mut VecGrid, grid: &RealGrid) {
    let (sx, sy, sz, is3) = dims!(grid);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let c = *grid.get(i, j, k);
        let mut grad = Vec3::new(c - grid.get(i - 1, j, k), c - grid.get(i, j - 1, k), c);
        if is3 { grad.z -= grid.get(i, j, k - 1); } else { grad.z = 0.0; }
        gradient.set(i, j, k, grad);
    }
}

/// Upstream GradientOp (centered, bnd=1).
pub fn gradient_op(gradient: &mut VecGrid, grid: &RealGrid) {
    let (sx, sy, sz, is3) = dims!(grid);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let mut grad = 0.5 * Vec3::new(grid.get(i + 1, j, k) - grid.get(i - 1, j, k), grid.get(i, j + 1, k) - grid.get(i, j - 1, k), 0.0);
        if is3 { grad.z = 0.5 * (grid.get(i, j, k + 1) - grid.get(i, j, k - 1)); }
        gradient.set(i, j, k, grad);
    }
}

/// Upstream LaplaceOp (bnd=1).
pub fn laplace_op(laplace: &mut RealGrid, grid: &RealGrid) {
    let (sx, sy, sz, is3) = dims!(grid);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let c = *grid.get(i, j, k);
        let mut v = (grid.get(i + 1, j, k) - 2.0 * c + grid.get(i - 1, j, k)) + (grid.get(i, j + 1, k) - 2.0 * c + grid.get(i, j - 1, k));
        if is3 { v += grid.get(i, j, k + 1) - 2.0 * c + grid.get(i, j, k - 1); }
        laplace.set(i, j, k, v);
    }
}

/// Upstream CurvatureOp (bnd=1).
pub fn curvature_op(curv: &mut RealGrid, grid: &RealGrid, h: Real) {
    let (sx, sy, sz, is3) = dims!(grid);
    let over_h = 1.0 / h;
    let oh2 = over_h * over_h;
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let g = |ii: i32, jj: i32, kk: i32| *grid.get(ii, jj, kk);
        let c = g(i, j, k);
        let x = 0.5 * (g(i + 1, j, k) - g(i - 1, j, k)) * over_h;
        let y = 0.5 * (g(i, j + 1, k) - g(i, j - 1, k)) * over_h;
        let xx = (g(i + 1, j, k) - 2.0 * c + g(i - 1, j, k)) * oh2;
        let yy = (g(i, j + 1, k) - 2.0 * c + g(i, j - 1, k)) * oh2;
        let xy = 0.25 * (g(i + 1, j + 1, k) + g(i - 1, j - 1, k) - g(i - 1, j + 1, k) - g(i + 1, j - 1, k)) * oh2;
        let mut v = x * x * yy + y * y * xx - 2.0 * x * y * xy;
        let mut denom = x * x + y * y;
        if is3 {
            let z = 0.5 * (g(i, j, k + 1) - g(i, j, k - 1)) * over_h;
            let zz = (g(i, j, k + 1) - 2.0 * c + g(i, j, k - 1)) * oh2;
            let xz = 0.25 * (g(i + 1, j, k + 1) + g(i - 1, j, k - 1) - g(i - 1, j, k + 1) - g(i + 1, j, k - 1)) * oh2;
            let yz = 0.25 * (g(i + 1, j + 1, k + 1) + g(i - 1, j - 1, k + 1) - g(i + 1, j - 1, k + 1) - g(i - 1, j + 1, k - 1)) * oh2;
            v += x * x * zz + z * z * xx + y * y * zz + z * z * yy - 2.0 * (x * z * xz + y * z * yz);
            denom += z * z;
        }
        curv.set(i, j, k, v / denom.max(VECTOR_EPSILON).powf(1.5));
    }
}

fn comp_of(v: Vec3, dim: i32) -> Real { match dim { 0 => v.x, 1 => v.y, 2 => v.z, _ => panic!("component {} out of range", dim) } }
fn set_comp(v: &mut Vec3, dim: i32, x: Real) { match dim { 0 => v.x = x, 1 => v.y = x, 2 => v.z = x, _ => panic!("component {} out of range", dim) } }

/// Upstream GetShiftedComponent (bnd=1; MAC-position averaging).
pub fn get_shifted_component(grid: &VecGrid, comp: &mut RealGrid, dim: i32) {
    let (sx, sy, sz, is3) = dims!(grid);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let mut sh = Vec3i::new(i, j, k);
        match dim { 0 => sh.x -= 1, 1 => sh.y -= 1, 2 => sh.z -= 1, _ => panic!("component {} out of range", dim) }
        let v = 0.5 * (comp_of(*grid.get(i, j, k), dim) + comp_of(*grid.get_pos(sh), dim));
        comp.set(i, j, k, v);
    }
}

/// Upstream GetComponent (flat).
pub fn get_component(grid: &VecGrid, comp: &mut RealGrid, dim: i32) {
    for idx in 0..grid.len() { comp.data_mut()[idx] = comp_of(grid.data()[idx], dim); }
}
/// Upstream SetComponent (flat).
pub fn set_component(grid: &mut VecGrid, comp: &RealGrid, dim: i32) {
    for idx in 0..grid.len() { let v = comp.data()[idx]; set_comp(&mut grid.data_mut()[idx], dim, v); }
}
/// Upstream GridNorm (norm() clamped-length semantics).
pub fn grid_norm_kernel(n: &mut RealGrid, grid: &VecGrid) {
    for idx in 0..grid.len() { n.data_mut()[idx] = norm(grid.data()[idx]); }
}
/// Upstream GetCentered kernel (bnd=1).
pub fn get_centered_kernel(center: &mut VecGrid, vel: &VecGrid) {
    let (sx, sy, sz, is3) = dims!(vel);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let c = *vel.get(i, j, k);
        let mut v = 0.5 * (c + Vec3::new(vel.get(i + 1, j, k).x, vel.get(i, j + 1, k).y, 0.0));
        if is3 { v.z += 0.5 * vel.get(i, j, k + 1).z; } else { v.z = 0.0; }
        center.set(i, j, k, v);
    }
}
/// Upstream GetMAC kernel (bnd=1).
pub fn get_mac_kernel(vel: &mut VecGrid, center: &VecGrid) {
    let (sx, sy, sz, is3) = dims!(center);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let c = *center.get(i, j, k);
        let mut v = 0.5 * (c + Vec3::new(center.get(i - 1, j, k).x, center.get(i, j - 1, k).y, 0.0));
        if is3 { v.z += 0.5 * center.get(i, j, k - 1).z; } else { v.z = 0.0; }
        vel.set(i, j, k, v);
    }
}
/// Upstream FillInBoundary (g parameter unused upstream; sequential kernel order).
pub fn fill_in_boundary(grid: &mut VecGrid, _g: i32) {
    let (sx, sy, sz, is3) = dims!(grid);
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if i == 0 { let v = *grid.get(i + 1, j, k); grid.set(i, j, k, v); }
        if j == 0 { let v = *grid.get(i, j + 1, k); grid.set(i, j, k, v); }
        if k == 0 { let v = *grid.get(i, j, k + 1); grid.set(i, j, k, v); }
        if i == sx - 1 { let v = *grid.get(i - 1, j, k); grid.set(i, j, k, v); }
        if j == sy - 1 { let v = *grid.get(i, j - 1, k); grid.set(i, j, k, v); }
        if k == sz - 1 { let v = *grid.get(i, j, k - 1); grid.set(i, j, k, v); }
    }
}

// --- mex converters (upstream kn_conv_*; 3-plane f64 layout) ---
fn conv_in_to_vec3(lin: &[f64], out: &mut VecGrid) {
    let n = out.len();
    assert!(lin.len() >= 3 * n, "mex input too small");
    for idx in 0..n { out.data_mut()[idx] = Vec3::new(lin[idx] as Real, lin[idx + n] as Real, lin[idx + 2 * n] as Real); }
}
fn conv_vec3_to_out(grid: &VecGrid, out: &mut [f64]) {
    let n = grid.len();
    assert!(out.len() >= 3 * n, "mex output too small");
    for idx in 0..n { let v = grid.data()[idx]; out[idx] = v.x as f64; out[idx + n] = v.y as f64; out[idx + 2 * n] = v.z as f64; }
}
pub fn kn_conv_mex_in_to_mac(lin: &[f64], out: &mut VecGrid) { conv_in_to_vec3(lin, out); }
pub fn kn_conv_mac_to_mex_out(grid: &VecGrid, out: &mut [f64]) { conv_vec3_to_out(grid, out); }
pub fn kn_conv_mex_in_to_vec3(lin: &[f64], out: &mut VecGrid) { conv_in_to_vec3(lin, out); }
pub fn kn_conv_vec3_to_mex_out(grid: &VecGrid, out: &mut [f64]) { conv_vec3_to_out(grid, out); }
pub fn kn_conv_mex_in_to_real(lin: &[f64], out: &mut RealGrid) {
    assert!(lin.len() >= out.len());
    for (c, o) in out.data_mut().iter_mut().zip(lin.iter()) { *c = *o as Real; }
}
pub fn kn_conv_real_to_mex_out(grid: &RealGrid, out: &mut [f64]) {
    assert!(out.len() >= grid.len());
    for (c, o) in out.iter_mut().zip(grid.data().iter()) { *c = *o as f64; }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    fn vecgrid_lin(size: Vec3i, is3: bool) -> VecGrid {
        let mut g = VecGrid::new(size, is3);
        for k in 0..size.z { for j in 0..size.y { for i in 0..size.x { g.set(i, j, k, Vec3::new(i as Real, j as Real, k as Real)); } } }
        g
    }
    #[test] fn invert_and_sumsqr() {
        let mut flags = FlagGrid::flag_new(Vec3i::new(3, 1, 1), false);
        flags.set_const(TYPE_FLUID); flags.set(2, 0, 0, TYPE_EMPTY);
        let mut g = RealGrid::new(Vec3i::new(3, 1, 1), false);
        g.data_mut().clone_from_slice(&[4.0, -2.0, 4.0]);
        invert_check_fluid(&flags, &mut g);
        assert_eq!(g.data(), &[0.25, -2.0, 4.0][..]);
        assert_eq!(grid_sum_sqr(&g), 0.0625 + 4.0 + 16.0);
    }
    #[test] fn curl_div_grad_laplace() {
        let size = Vec3i::new(5, 5, 5);
        let lin = vecgrid_lin(size, true);
        let mut dst = VecGrid::new(size, true);
        curl_op(&lin, &mut dst);
        assert_eq!(dst[(2, 2, 2)], Vec3::ZERO);
        let mut spin = VecGrid::new(size, true);
        for k in 0..5 { for j in 0..5 { for i in 0..5 { spin.set(i, j, k, Vec3::new(0.0, i as Real, 0.0)); } } }
        curl_op(&spin, &mut dst);
        assert!((dst[(2, 2, 2)].z - 1.0).abs() < 1e-6, "{:?}", dst[(2, 2, 2)]);
        let mut div = RealGrid::new(size, true);
        divergence_op_mac(&mut div, &lin);
        assert!((div[(2, 2, 2)] - 3.0).abs() < 1e-6);
        let mut phi = RealGrid::new(size, true);
        for k in 0..5 { for j in 0..5 { for i in 0..5 { phi.set(i, j, k, i as Real + 10.0 * j as Real + 100.0 * k as Real); } } }
        let mut grad = VecGrid::new(size, true);
        gradient_op_mac(&mut grad, &phi);
        assert_eq!(grad[(2, 2, 2)], Vec3::new(1.0, 10.0, 100.0));
        gradient_op(&mut grad, &phi);
        assert_eq!(grad[(2, 2, 2)], Vec3::new(1.0, 10.0, 100.0));
        let mut lap = RealGrid::new(size, true);
        let mut quad = RealGrid::new(size, true);
        for k in 0..5 { for j in 0..5 { for i in 0..5 { quad.set(i, j, k, (i * i) as Real); } } }
        laplace_op(&mut lap, &quad);
        assert!((lap[(2, 2, 2)] - 2.0).abs() < 1e-6);
    }
    #[test] fn curvature_value() {
        let size = Vec3i::new(5, 5, 1);
        let mut phi = RealGrid::new(size, false);
        for j in 0..5 { for i in 0..5 { phi.set(i, j, 0, (i * i + j * j) as Real); } }
        let mut curv = RealGrid::new(size, false);
        curvature_op(&mut curv, &phi, 1.0);
        let expect = 64.0f32 / 32.0f32.powf(1.5);
        assert!((curv[(2, 2, 0)] - expect).abs() < 1e-5, "{} vs {}", curv[(2, 2, 0)], expect);
    }
    #[test] fn components_centered_mac_fill() {
        let size = Vec3i::new(5, 5, 5);
        let lin = vecgrid_lin(size, true);
        let mut comp = RealGrid::new(size, true);
        get_component(&lin, &mut comp, 1);
        assert_eq!(comp[(3, 2, 1)], 2.0);
        let mut back = VecGrid::new(size, true);
        set_component(&mut back, &comp, 1);
        assert_eq!(back[(3, 2, 1)].y, 2.0);
        get_shifted_component(&lin, &mut comp, 0);
        assert!((comp[(3, 2, 2)] - 2.5).abs() < 1e-6);
        let mut nrm = RealGrid::new(Vec3i::new(1, 1, 1), false);
        let mut one = VecGrid::new(Vec3i::new(1, 1, 1), false); one.set_const(Vec3::new(3.0, 4.0, 0.0));
        grid_norm_kernel(&mut nrm, &one);
        assert_eq!(nrm[0], 5.0);
        let mut center = VecGrid::new(size, true);
        get_centered_kernel(&mut center, &lin);
        assert_eq!(center[(2, 2, 2)], lin.get_centered(2, 2, 2));
        let mut vel = VecGrid::new(size, true);
        get_mac_kernel(&mut vel, &center);
        assert_eq!(vel[(2, 2, 2)], lin[(2, 2, 2)]);
        let mut f = vecgrid_lin(size, true);
        f.set(0, 2, 2, Vec3::ZERO); f.set(4, 2, 2, Vec3::ZERO);
        fill_in_boundary(&mut f, 0);
        assert_eq!(f[(0, 2, 2)], Vec3::new(1.0, 2.0, 2.0));
        assert_eq!(f[(4, 2, 2)], Vec3::new(3.0, 2.0, 2.0));
    }
    #[test] fn mex_roundtrip() {
        let mut g = VecGrid::new(Vec3i::new(2, 2, 1), false);
        g.set(1, 0, 0, Vec3::new(1.0, 2.0, 3.0));
        let mut out = vec![0.0f64; 12];
        kn_conv_vec3_to_mex_out(&g, &mut out);
        let mut back = VecGrid::new(Vec3i::new(2, 2, 1), false);
        kn_conv_mex_in_to_vec3(&out, &mut back);
        assert_eq!(back.data(), g.data());
        let mut r = RealGrid::new(Vec3i::new(2, 2, 1), false);
        kn_conv_mex_in_to_real(&out, &mut r);
        assert_eq!(r[(1, 0, 0)], 1.0);
        let mut rout = vec![0.0f64; 4];
        kn_conv_real_to_mex_out(&r, &mut rout);
        assert_eq!(rout[1], 1.0);
    }
}