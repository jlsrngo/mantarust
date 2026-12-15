//! Port of upstream source/plugin/tfplugins.cpp.
//! Deviations: PyArrayContainer feature buffers become &mut [Real]
//! slices with identical offset arithmetic; floodFillRegion recursion
//! becomes iterative stack with identical flat-index neighbor
//! semantics (including row wraparound), guarded at flat bounds
//! (upstream reads out of bounds there).

use crate::grid::{cell_type::*, FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::particle::{BasicParticleSystem, ParticleDataImpl};
use crate::vectorbase::{Real, Vec3};

/// Upstream knSimpleNumpyTest kernel (bnd=0).
pub fn kn_simple_numpy_test(grid: &mut RealGrid, np: &[f32], scale: Real) {
    let (sx, sy, sz, is3) = (grid.get_size_x(), grid.get_size_y(), grid.get_size_z(), grid.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let v = grid.get(i, j, k) + scale * np[(j * sx + i) as usize] as Real;
        grid.set(i, j, k, v);
    }
}
/// Upstream simpleNumpyTest.
pub fn simple_numpy_test(grid: &mut RealGrid, np: &[f32], scale: Real) {
    kn_simple_numpy_test(grid, np, scale);
}

/// Upstream knExtractFeatureVel kernel (pts).
pub fn kn_extract_feature_vel(particles: &BasicParticleSystem, fv: &mut [Real], n_row: i64, off_begin: i64, vel: &VecGrid, scale: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32, window: i32) {
    let is3 = vel.is_3d();
    let k_lo = if is3 { -window } else { 0 };
    let k_hi = if is3 { window } else { 0 };
    let dim = if is3 { 3 } else { 2 } as i64;
    for idx in 0..particles.size() as usize {
        if !particles.is_active(idx as i64) { continue; }
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        let off_idx = idx as i64 * n_row;
        let mut off_stencil = 0i64;
        for i in -window..=window {
            for j in -window..=window {
                for k in k_lo..=k_hi {
                    let pos_s = particles.data[idx].pos + Vec3::new(i as Real, j as Real, k as Real);
                    let vel_s = vel.mac_get_interpolated(pos_s) * scale;
                    let off_vel = (off_idx + off_begin + off_stencil * dim) as usize;
                    fv[off_vel] = vel_s.x;
                    fv[off_vel + 1] = vel_s.y;
                    if is3 { fv[off_vel + 2] = vel_s.z; }
                    off_stencil += 1;
                }
            }
        }
    }
}
/// Upstream extractFeatureVel.
pub fn extract_feature_vel(fv: &mut [Real], n_row: i64, off_begin: i64, particles: &BasicParticleSystem, vel: &VecGrid, scale: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32, window: i32) {
    kn_extract_feature_vel(particles, fv, n_row, off_begin, vel, scale, ptype, exclude, window);
}

/// Upstream knExtractFeaturePhi kernel (pts).
pub fn kn_extract_feature_phi(particles: &BasicParticleSystem, fv: &mut [Real], n_row: i64, off_begin: i64, phi: &RealGrid, scale: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32, window: i32) {
    let is3 = phi.is_3d();
    let k_lo = if is3 { -window } else { 0 };
    let k_hi = if is3 { window } else { 0 };
    for idx in 0..particles.size() as usize {
        if !particles.is_active(idx as i64) { continue; }
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        let off_idx = idx as i64 * n_row;
        let mut off_stencil = 0i64;
        for i in -window..=window {
            for j in -window..=window {
                for k in k_lo..=k_hi {
                    let pos_s = particles.data[idx].pos + Vec3::new(i as Real, j as Real, k as Real);
                    let phi_s = phi.get_interpolated(pos_s) * scale;
                    let off_phi = (off_idx + off_begin + off_stencil) as usize;
                    fv[off_phi] = phi_s;
                    off_stencil += 1;
                }
            }
        }
    }
}
/// Upstream extractFeaturePhi.
pub fn extract_feature_phi(fv: &mut [Real], n_row: i64, off_begin: i64, particles: &BasicParticleSystem, phi: &RealGrid, scale: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32, window: i32) {
    kn_extract_feature_phi(particles, fv, n_row, off_begin, phi, scale, ptype, exclude, window);
}

/// Upstream knExtractFeatureGeo kernel (pts).
pub fn kn_extract_feature_geo(particles: &BasicParticleSystem, fv: &mut [Real], n_row: i64, off_begin: i64, geo: &FlagGrid, scale: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32, window: i32) {
    let is3 = geo.is_3d();
    let k_lo = if is3 { -window } else { 0 };
    let k_hi = if is3 { window } else { 0 };
    for idx in 0..particles.size() as usize {
        if !particles.is_active(idx as i64) { continue; }
        if let Some(t) = ptype { if t.data[idx] & exclude != 0 { continue; } }
        let off_idx = idx as i64 * n_row;
        let mut off_stencil = 0i64;
        for i in -window..=window {
            for j in -window..=window {
                for k in k_lo..=k_hi {
                    let pos_s = particles.data[idx].pos + Vec3::new(i as Real, j as Real, k as Real);
                    let geo_s = geo.get_at(pos_s) as Real * scale;
                    let off_geo = (off_idx + off_begin + off_stencil) as usize;
                    fv[off_geo] = geo_s;
                    off_stencil += 1;
                }
            }
        }
    }
}
/// Upstream extractFeatureGeo.
pub fn extract_feature_geo(fv: &mut [Real], n_row: i64, off_begin: i64, particles: &BasicParticleSystem, geo: &FlagGrid, scale: Real, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32, window: i32) {
    kn_extract_feature_geo(particles, fv, n_row, off_begin, geo, scale, ptype, exclude, window);
}

/// Upstream floodFillRegion (iterative; flat-index neighbor semantics).
pub fn flood_fill_region(r: &mut Grid<i32>, flags: &FlagGrid, idx: i64, c: i32, ty: i32) {
    let len = flags.len() as i64;
    let (stride_x, stride_y, stride_z) = (1i64, flags.base().get_stride_y(), flags.base().get_stride_z());
    let is3 = flags.is_3d();
    let mut stack: Vec<i64> = vec![idx];
    r.data_mut()[idx as usize] = c;
    while let Some(cur) = stack.pop() {
        let mut try_nb = |nb: i64, stack: &mut Vec<i64>| {
            if nb >= 0 && nb < len && (flags.data()[nb as usize] & ty) != 0 && r.data()[nb as usize] == 0 {
                r.data_mut()[nb as usize] = c;
                stack.push(nb);
            }
        };
        try_nb(cur - stride_x, &mut stack);
        try_nb(cur + stride_x, &mut stack);
        try_nb(cur - stride_y, &mut stack);
        try_nb(cur + stride_y, &mut stack);
        if is3 {
            try_nb(cur - stride_z, &mut stack);
            try_nb(cur + stride_z, &mut stack);
        }
    }
}

/// Upstream getRegions.
pub fn get_regions(r: &mut Grid<i32>, flags: &FlagGrid, ctype: i32) -> i32 {
    r.clear();
    let mut n_regions = 0i32;
    for idx in 0..flags.len() as i64 {
        if (flags.data()[idx as usize] & ctype) != 0 && r.data()[idx as usize] == 0 {
            n_regions += 1;
            flood_fill_region(r, flags, idx, n_regions, ctype);
        }
    }
    n_regions
}

/// Upstream getRegionalCounts.
pub fn get_regional_counts(r: &mut Grid<i32>, flags: &FlagGrid, ctype: i32) {
    let n_regions = get_regions(r, flags, ctype);
    let mut cnt = vec![0i32; (n_regions + 1) as usize];
    for idx in 0..flags.len() {
        let rv = r.data()[idx];
        if rv > 0 {
            cnt[rv as usize] += 1;
        }
    }
    for idx in 0..flags.len() {
        let rv = r.data()[idx];
        r.data_mut()[idx] = cnt[rv as usize];
    }
}

/// Upstream extendRegion.
pub fn extend_region(flags: &mut FlagGrid, region: i32, exclude: i32, depth: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    let (big_i, big_j, big_k) = (sx - 1, sy - 1, sz - 1);
    for _d in 0..depth {
        let mut update: Vec<i64> = Vec::new();
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            if *flags.get(i, j, k) & exclude != 0 { continue; }
            let hit = (i > 0 && (*flags.get(i - 1, j, k) & region) != 0)
                || (i < big_i && (*flags.get(i + 1, j, k) & region) != 0)
                || (j > 0 && (*flags.get(i, j - 1, k) & region) != 0)
                || (j < big_j && (*flags.get(i, j + 1, k) & region) != 0)
                || (is3 && ((k > 0 && (*flags.get(i, j, k - 1) & region) != 0) || (k < big_k && (*flags.get(i, j, k + 1) & region) != 0)));
            if hit {
                update.push(flags.base().index(i, j, k));
            }
        }
        for idx in update {
            flags.data_mut()[idx as usize] = region;
        }
    }
}

/// Upstream knMarkSmallRegions kernel (idx).
pub fn kn_mark_small_regions(flags: &mut FlagGrid, rcnt: &Grid<i32>, mark: i32, exclude: i32, th: i32) {
    for idx in 0..flags.len() {
        if flags.data()[idx] & exclude != 0 { continue; }
        if rcnt.data()[idx] <= th {
            flags.data_mut()[idx] = mark;
        }
    }
}
/// Upstream markSmallRegions.
pub fn mark_small_regions(flags: &mut FlagGrid, rcnt: &Grid<i32>, mark: i32, exclude: i32, th: i32) {
    kn_mark_small_regions(flags, rcnt, mark, exclude, th);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::particle::PdataInt;
    use crate::vectorbase::Vec3i;

    #[test] fn numpy_test_kernel_exact() {
        let size = Vec3i::new(3, 2, 2);
        let mut grid = RealGrid::new(size, true);
        let np: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        kn_simple_numpy_test(&mut grid, &np, 2.0);
        assert_eq!(grid[(0, 0, 0)], 2.0);
        assert_eq!(grid[(2, 0, 1)], 6.0);
        assert_eq!(grid[(1, 1, 0)], 10.0);
        assert_eq!(grid[(2, 1, 1)], 12.0);
    }

    #[test] fn features_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut vel = VecGrid::mac_new(size, true);
        vel.set_const(Vec3::new(1.0, 2.0, 3.0));
        let mut parts = BasicParticleSystem::basic_new();
        parts.add_particle(Vec3::new(4.5, 4.5, 4.5));
        parts.add_particle(Vec3::new(4.5, 4.5, 4.5));
        let mut fv = vec![-1.0f32; 81 * 2];
        extract_feature_vel(&mut fv, 81, 0, &parts, &vel, 2.0, None, 0, 1);
        for s in 0..27 {
            assert_eq!(fv[s * 3], 2.0);
            assert_eq!(fv[s * 3 + 1], 4.0);
            assert_eq!(fv[s * 3 + 2], 6.0);
            assert_eq!(fv[81 + s * 3 + 2], 6.0);
        }
        // phi features: phi(i)=i+0.5 (center values), offsets sample centers 3,4,5 in x
        let mut phi = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            phi.set(i, j, k, i as Real + 0.5);
        } } }
        let mut fv2 = vec![-1.0f32; 54];
        extract_feature_phi(&mut fv2, 27, 0, &parts, &phi, 1.0, None, 0, 1);
        assert_eq!(fv2[0], 3.5);
        assert_eq!(fv2[13], 4.5);
        assert_eq!(fv2[26], 5.5);
        // geo features + exclusion
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let mut fv3 = vec![-1.0f32; 54];
        extract_feature_geo(&mut fv3, 27, 0, &parts, &flags, 1.0, None, 0, 1);
        assert!(fv3.iter().all(|v| *v == 1.0));
        let ptype = PdataInt::from_data(vec![8, 0]);
        let mut fv4 = vec![-1.0f32; 54];
        kn_extract_feature_geo(&parts, &mut fv4, 27, 0, &flags, 1.0, Some(&ptype), 8, 1);
        assert!(fv4[..27].iter().all(|v| *v == -1.0));
        assert!(fv4[27..].iter().all(|v| *v == 1.0));
    }

    #[test] fn regions_exact() {
        let size = Vec3i::new(9, 9, 1);
        let mut flags = FlagGrid::flag_new(size, false);
        flags.set_const(TYPE_OBSTACLE);
        // region A: 2x2 block of fluid at (1..2, 1..2); region B: single cell (6,6)
        flags.set(1, 1, 0, TYPE_FLUID);
        flags.set(2, 1, 0, TYPE_FLUID);
        flags.set(1, 2, 0, TYPE_FLUID);
        flags.set(2, 2, 0, TYPE_FLUID);
        flags.set(6, 6, 0, TYPE_FLUID);
        let mut r = Grid::<i32>::new(size, false);
        let n = get_regions(&mut r, &flags, TYPE_FLUID);
        assert_eq!(n, 2);
        assert_eq!(r[(1, 1, 0)], 1);
        assert_eq!(r[(2, 2, 0)], 1);
        assert_eq!(r[(6, 6, 0)], 2);
        assert_eq!(r[(0, 0, 0)], 0);
        let mut r2 = r.clone();
        get_regional_counts(&mut r2, &flags, TYPE_FLUID);
        assert_eq!(r2[(1, 1, 0)], 4);
        assert_eq!(r2[(6, 6, 0)], 1);
        assert_eq!(r2[(0, 0, 0)], 0);
        // extend region (bit pattern TYPE_FLUID=1) by depth 1 into EMPTY ring cells
        let mut flags2 = FlagGrid::flag_new(size, false);
        flags2.set_const(TYPE_EMPTY);
        flags2.set(1, 1, 0, TYPE_FLUID);
        flags2.set(2, 1, 0, TYPE_FLUID);
        flags2.set(1, 2, 0, TYPE_FLUID);
        flags2.set(2, 2, 0, TYPE_FLUID);
        flags2.set(6, 6, 0, TYPE_FLUID);
        extend_region(&mut flags2, TYPE_FLUID, TYPE_OBSTACLE, 1);
        assert_eq!(flags2[(3, 1, 0)], TYPE_FLUID);
        assert_eq!(flags2[(1, 3, 0)], TYPE_FLUID);
        assert_eq!(flags2[(3, 3, 0)], TYPE_EMPTY); // diagonal: not 4-connected
        assert_eq!(flags2[(5, 6, 0)], TYPE_FLUID);
        assert_eq!(flags2[(4, 4, 0)], TYPE_EMPTY);
        // mark small regions: region B count 1 <= 1 -> marked; A count 4 stays
        let mut flags3 = flags.clone();
        mark_small_regions(&mut flags3, &r2, TYPE_EMPTY, TYPE_FLUID, 1);
        // cells not excluded (not fluid): rcnt 0 <=1 -> marked EMPTY; fluid cells excluded stay
        assert_eq!(flags3[(6, 6, 0)], TYPE_FLUID);
        assert_eq!(flags3[(0, 0, 0)], TYPE_EMPTY);
    }
}