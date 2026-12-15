//! Port of upstream source/kernel.h + kernel.cpp.
//!
//! Upstream KernelBase is constructed from GridBase / Grid4dBase getters;
//! here those getters are plain parameters (grid.rs is roadmap step 5 and
//! will pass its sizes/strides). The C preprocessor loop macros
//! (FOR_IJK_BND, FOR_IDX, ...) become equivalent iterators below, in the
//! same k/j/i nesting order. TBB/OpenMP kernel execution modes are not
//! ported (sequential iterators first).

use crate::general::IndexInt;

/// Upstream struct KernelBase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelBase {
    pub max_x: i32,
    pub max_y: i32,
    pub max_z: i32,
    pub min_z: i32,
    pub max_t: i32,
    pub min_t: i32,
    /// Upstream X (strideX), Y (strideY), Z (strideZ).
    pub x_stride: i32,
    pub y_stride: i32,
    pub z_stride: i32,
    /// Upstream dimT (strideT).
    pub dim_t: i32,
    pub size: IndexInt,
}
impl KernelBase {
    /// Upstream KernelBase(IndexInt num) (idx mode).
    pub fn from_num(num: IndexInt) -> Self {
        Self { max_x: 0, max_y: 0, max_z: 0, min_z: 0, max_t: 0, min_t: 0, x_stride: 0, y_stride: 0, z_stride: 0, dim_t: 0, size: num }
    }
    /// Upstream KernelBase(const GridBase*, bnd), from GridBase getters:
    /// getSizeX/Y/Z, is3D(), getStrideX/Y/Z().
    pub fn from_grid(size_x: i32, size_y: i32, size_z: i32, is_3d: bool,
                     stride_x: i32, stride_y: i32, stride_z: i32, bnd: i32) -> Self {
        Self {
            max_x: size_x - bnd,
            max_y: size_y - bnd,
            max_z: if is_3d { size_z - bnd } else { 1 },
            min_z: if is_3d { bnd } else { 0 },
            max_t: 1,
            min_t: 0,
            x_stride: stride_x,
            y_stride: stride_y,
            z_stride: stride_z,
            dim_t: 0,
            size: size_x as IndexInt * size_y as IndexInt * size_z as IndexInt,
        }
    }
    /// Upstream KernelBase(const Grid4dBase*, bnd), from Grid4dBase getters:
    /// getSizeX/Y/Z/T, getStrideX/Y/Z/T().
    pub fn from_grid4d(size_x: i32, size_y: i32, size_z: i32, size_t: i32,
                       stride_x: i32, stride_y: i32, stride_z: i32, stride_t: i32, bnd: i32) -> Self {
        Self {
            max_x: size_x - bnd,
            max_y: size_y - bnd,
            max_z: size_z - bnd,
            min_z: bnd,
            max_t: size_t - bnd,
            min_t: bnd,
            x_stride: stride_x,
            y_stride: stride_y,
            z_stride: stride_z,
            dim_t: stride_t,
            size: size_x as IndexInt * size_y as IndexInt * size_z as IndexInt * size_t as IndexInt,
        }
    }
}

/// Upstream FOR_IJK_BND(grid, bnd): k outer, then j, then i inner;
/// z collapsed to a single plane for 2D grids.
pub fn for_ijk_bnd(size_x: i32, size_y: i32, size_z: i32, is_3d: bool, bnd: i32)
    -> impl Iterator<Item = (i32, i32, i32)> {
    let k_min = if is_3d { bnd } else { 0 };
    let k_max = if is_3d { size_z - bnd } else { 1 };
    (k_min..k_max).flat_map(move |k| (bnd..size_y - bnd).flat_map(move |j| (bnd..size_x - bnd).map(move |i| (i, j, k))))
}

/// Upstream FOR_IJK(grid) = FOR_IJK_BND(grid, 0).
pub fn for_ijk(size_x: i32, size_y: i32, size_z: i32, is_3d: bool) -> impl Iterator<Item = (i32, i32, i32)> {
    for_ijk_bnd(size_x, size_y, size_z, is_3d, 0)
}

/// Upstream FOR_IJK_REVERSE(grid): descending k, j, i.
pub fn for_ijk_reverse(size_x: i32, size_y: i32, size_z: i32) -> impl Iterator<Item = (i32, i32, i32)> {
    ((0..size_z).rev()).flat_map(move |k| ((0..size_y).rev()).flat_map(move |j| ((0..size_x).rev()).map(move |i| (i, j, k))))
}

/// Upstream FOR_IDX(grid): flat index 0..sizeX*sizeY*sizeZ.
pub fn for_idx(size_x: i32, size_y: i32, size_z: i32) -> impl Iterator<Item = IndexInt> {
    0..(size_x as IndexInt * size_y as IndexInt * size_z as IndexInt)
}

/// Upstream FOR_IJKT_BND(grid, bnd): t outer, then k, j, i;
/// z/t collapsed for non-3D/non-4D grids.
pub fn for_ijkt_bnd(size_x: i32, size_y: i32, size_z: i32, size_t: i32, is_3d: bool, is_4d: bool, bnd: i32)
    -> impl Iterator<Item = (i32, i32, i32, i32)> {
    let t_min = if is_4d { bnd } else { 0 };
    let t_max = if is_4d { size_t - bnd } else { 1 };
    let k_min = if is_3d { bnd } else { 0 };
    let k_max = if is_3d { size_z - bnd } else { 1 };
    (t_min..t_max).flat_map(move |t| (k_min..k_max).flat_map(move |k| (bnd..size_y - bnd).flat_map(move |j| (bnd..size_x - bnd).map(move |i| (i, j, k, t)))))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn from_num() {
        let k = KernelBase::from_num(1234);
        assert_eq!(k.size, 1234); assert_eq!(k.max_x, 0); assert_eq!(k.max_t, 0); assert_eq!(k.dim_t, 0);
    }
    #[test] fn from_grid_2d_and_3d() {
        let k2 = KernelBase::from_grid(10, 8, 1, false, 1, 10, 80, 1);
        assert_eq!((k2.max_x, k2.max_y, k2.max_z, k2.min_z), (9, 7, 1, 0));
        assert_eq!((k2.max_t, k2.min_t, k2.dim_t), (1, 0, 0));
        assert_eq!(k2.size, 80);
        let k3 = KernelBase::from_grid(10, 8, 6, true, 1, 10, 80, 2);
        assert_eq!((k3.max_x, k3.max_y, k3.max_z, k3.min_z), (8, 6, 4, 2));
        assert_eq!(k3.size, 480);
    }
    #[test] fn from_grid4d() {
        let k = KernelBase::from_grid4d(4, 4, 4, 3, 1, 4, 16, 64, 1);
        assert_eq!((k.max_x, k.max_y, k.max_z, k.min_z), (3, 3, 3, 1));
        assert_eq!((k.max_t, k.min_t, k.dim_t), (2, 1, 64));
        assert_eq!(k.size, 192);
    }
    #[test] fn ijk_ranges() {
        let all: Vec<_> = for_ijk(3, 2, 2, true).collect();
        assert_eq!(all.len(), 12);
        assert_eq!(all[0], (0, 0, 0)); assert_eq!(all[11], (2, 1, 1));
        assert_eq!(for_ijk_bnd(5, 5, 5, true, 1).count(), 27);
        assert_eq!(for_ijk_bnd(4, 3, 1, false, 0).count(), 12); // 2D: z collapsed, same count
        assert!(for_ijk_bnd(4, 3, 1, false, 0).all(|(_, _, k)| k == 0));
        let rev: Vec<_> = for_ijk_reverse(2, 2, 2).collect();
        assert_eq!(rev[0], (1, 1, 1)); assert_eq!(rev[7], (0, 0, 0));
        assert_eq!(for_idx(2, 3, 4).count(), 24);
        assert_eq!(for_ijkt_bnd(3, 3, 3, 2, true, true, 1).count(), 0); // t range 1..1 is empty
        assert_eq!(for_ijkt_bnd(5, 5, 5, 5, true, true, 1).count(), 81);
        assert_eq!(for_ijkt_bnd(3, 3, 1, 1, false, false, 0).count(), 9);
    }
}