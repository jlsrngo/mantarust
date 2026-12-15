//! Port of upstream source/plugin/numpyconvert.cpp.
//! Deviation: PyArrayContainer (numpy C-API) becomes typed slices +
//! explicit dims [z,y,x]; upstream assertMsg becomes panic with the
//! same messages. Layout/copy semantics identical (flat index order).

use crate::grid::{FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::particle::ParticleDataImpl;
use crate::vectorbase::{Real, Vec3, Vec3i};

fn check_dims_scalar(dims: [usize; 3], size: Vec3i) {
    let total = dims[0] * dims[1] * dims[2];
    let grid_size = (size.x * size.y * size.z) as usize;
    assert!(total == grid_size, "The size of the numpy array doesn't match the size of the Grid!");
    assert!(
        dims[0] == size.z as usize && dims[1] == size.y as usize && dims[2] == size.x as usize,
        "The dimensions of source numpy array ({}, {}, {}) and target grid ({}, {}, {}) do not match!",
        dims[2], dims[1], dims[0], size.x, size.y, size.z
    );
}
fn check_dims_vector(dims: [usize; 3], size: Vec3i, total_elements: usize) {
    let grid_size = (size.x * size.y * size.z * 3) as usize;
    assert!(total_elements == grid_size, "The size of the numpy array doesn't match the size of the grid!");
    assert!(
        dims[0] == size.z as usize && dims[1] == size.y as usize && dims[2] == size.x as usize,
        "The dimensions of source numpy array ({}, {}, {}) and target grid ({}, {}, {}) do not match!",
        dims[2], dims[1], dims[0], size.x, size.y, size.z
    );
}

/// Upstream copyArrayToGridScalar<Real> from f32 source.
pub fn copy_array_to_grid_real_f32(source: &[f32], dims: [usize; 3], target: &mut RealGrid) {
    check_dims_scalar(dims, target.get_size());
    target.set_const(0.0);
    for idx in 0..target.len() {
        target.data_mut()[idx] = source[idx] as Real;
    }
}
/// Upstream copyArrayToGridScalar<Real> from f64 source.
pub fn copy_array_to_grid_real_f64(source: &[f64], dims: [usize; 3], target: &mut RealGrid) {
    check_dims_scalar(dims, target.get_size());
    target.set_const(0.0);
    for idx in 0..target.len() {
        target.data_mut()[idx] = source[idx] as Real;
    }
}
/// Upstream copyArrayToGridScalar<Real> from i32 source (cast).
pub fn copy_array_to_grid_real_i32(source: &[i32], dims: [usize; 3], target: &mut RealGrid) {
    check_dims_scalar(dims, target.get_size());
    target.set_const(0.0);
    for idx in 0..target.len() {
        target.data_mut()[idx] = source[idx] as Real;
    }
}
/// Upstream copyGridToArrayScalar<Real> into f32 target.
pub fn copy_grid_to_array_real_f32(source: &RealGrid, target: &mut [f32], dims: [usize; 3]) {
    check_dims_scalar(dims, source.get_size());
    for (idx, v) in source.data().iter().enumerate() {
        target[idx] = *v as f32;
    }
}
/// Upstream copyGridToArrayScalar<Real> into f64 target.
pub fn copy_grid_to_array_real_f64(source: &RealGrid, target: &mut [f64], dims: [usize; 3]) {
    check_dims_scalar(dims, source.get_size());
    for (idx, v) in source.data().iter().enumerate() {
        target[idx] = *v as f64;
    }
}
/// Upstream copyArrayToGridScalar<FlagGrid> from i32 source.
pub fn copy_array_to_grid_flag_i32(source: &[i32], dims: [usize; 3], target: &mut FlagGrid) {
    check_dims_scalar(dims, target.get_size());
    target.set_const(0);
    for idx in 0..target.len() {
        target.data_mut()[idx] = source[idx];
    }
}
/// Upstream copyArrayToGridScalar<FlagGrid> from f32 source (cast).
pub fn copy_array_to_grid_flag_f32(source: &[f32], dims: [usize; 3], target: &mut FlagGrid) {
    check_dims_scalar(dims, target.get_size());
    target.set_const(0);
    for idx in 0..target.len() {
        target.data_mut()[idx] = source[idx] as i32;
    }
}
/// Upstream copyGridToArrayScalar<FlagGrid> into i32 target.
pub fn copy_grid_to_array_flag_i32(source: &FlagGrid, target: &mut [i32], dims: [usize; 3]) {
    check_dims_scalar(dims, source.get_size());
    for (idx, v) in source.data().iter().enumerate() {
        target[idx] = *v;
    }
}
/// Upstream copyGridToArrayScalar<FlagGrid> into f32 target (cast).
pub fn copy_grid_to_array_flag_f32(source: &FlagGrid, target: &mut [f32], dims: [usize; 3]) {
    check_dims_scalar(dims, source.get_size());
    for (idx, v) in source.data().iter().enumerate() {
        target[idx] = *v as f32;
    }
}
/// Upstream copyArrayToGridLevelset (= RealGrid f32).
pub fn copy_array_to_grid_levelset_f32(source: &[f32], dims: [usize; 3], target: &mut RealGrid) {
    copy_array_to_grid_real_f32(source, dims, target);
}
/// Upstream copyGridToArrayLevelset (= RealGrid f32).
pub fn copy_grid_to_array_levelset_f32(source: &RealGrid, target: &mut [f32], dims: [usize; 3]) {
    copy_grid_to_array_real_f32(source, target, dims);
}

/// Upstream copyArrayToGridVector<Grid<Vec3>> from f32 source.
pub fn copy_array_to_grid_vec3_f32(source: &[f32], dims: [usize; 3], target: &mut VecGrid) {
    check_dims_vector(dims, target.get_size(), source.len());
    for idx in 0..target.len() {
        target.data_mut()[idx] = Vec3::new(source[idx * 3], source[idx * 3 + 1], source[idx * 3 + 2]);
    }
}
/// Upstream copyArrayToGridVector<Grid<Vec3>> from f64 source.
pub fn copy_array_to_grid_vec3_f64(source: &[f64], dims: [usize; 3], target: &mut VecGrid) {
    check_dims_vector(dims, target.get_size(), source.len());
    for idx in 0..target.len() {
        target.data_mut()[idx] = Vec3::new(source[idx * 3] as Real, source[idx * 3 + 1] as Real, source[idx * 3 + 2] as Real);
    }
}
/// Upstream copyGridToArrayVector<Grid<Vec3>> into f32 target.
pub fn copy_grid_to_array_vec3_f32(source: &VecGrid, target: &mut [f32], dims: [usize; 3]) {
    check_dims_vector(dims, source.get_size(), target.len());
    for (idx, v) in source.data().iter().enumerate() {
        target[idx * 3] = v.x;
        target[idx * 3 + 1] = v.y;
        target[idx * 3 + 2] = v.z;
    }
}
/// Upstream copyGridToArrayVector<Grid<Vec3>> into f64 target.
pub fn copy_grid_to_array_vec3_f64(source: &VecGrid, target: &mut [f64], dims: [usize; 3]) {
    check_dims_vector(dims, source.get_size(), target.len());
    for (idx, v) in source.data().iter().enumerate() {
        target[idx * 3] = v.x as f64;
        target[idx * 3 + 1] = v.y as f64;
        target[idx * 3 + 2] = v.z as f64;
    }
}

/// Upstream copyArrayToPdataInt.
pub fn copy_array_to_pdata_int(source: &[i32], target: &mut ParticleDataImpl<i32>) {
    assert!(source.len() == target.data.len(), "The size of the numpy array doesn't match the size of the pdata field!");
    target.data.copy_from_slice(source);
}
/// Upstream copyPdataToArrayInt.
pub fn copy_pdata_to_array_int(source: &ParticleDataImpl<i32>, target: &mut [i32]) {
    assert!(target.len() == source.data.len(), "The size of the numpy array doesn't match the size of the pdata field!");
    target.copy_from_slice(&source.data);
}
/// Upstream copyArrayToPdataReal.
pub fn copy_array_to_pdata_real(source: &[Real], target: &mut ParticleDataImpl<Real>) {
    assert!(source.len() == target.data.len(), "The size of the numpy array doesn't match the size of the pdata field!");
    target.data.copy_from_slice(source);
}
/// Upstream copyPdataToArrayReal.
pub fn copy_pdata_to_array_real(source: &ParticleDataImpl<Real>, target: &mut [Real]) {
    assert!(target.len() == source.data.len(), "The size of the numpy array doesn't match the size of the pdata field!");
    target.copy_from_slice(&source.data);
}
/// Upstream copyArrayToPdataVec3.
pub fn copy_array_to_pdata_vec3(source: &[Real], target: &mut ParticleDataImpl<Vec3>) {
    assert!(source.len() == target.data.len() * 3, "The size of the numpy array doesn't match the size of the pdata field!");
    for (i, v) in target.data.iter_mut().enumerate() {
        *v = Vec3::new(source[i * 3], source[i * 3 + 1], source[i * 3 + 2]);
    }
}
/// Upstream copyPdataToArrayVec3.
pub fn copy_pdata_to_array_vec3(source: &ParticleDataImpl<Vec3>, target: &mut [Real]) {
    assert!(target.len() == source.data.len() * 3, "The size of the numpy array doesn't match the size of the pdata field!");
    for (i, v) in source.data.iter().enumerate() {
        target[i * 3] = v.x;
        target[i * 3 + 1] = v.y;
        target[i * 3 + 2] = v.z;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    use crate::particle::{PdataInt, PdataReal, PdataVec3};

    #[test] fn scalar_roundtrip_exact() {
        let size = Vec3i::new(3, 2, 2);
        let mut grid = RealGrid::new(size, true);
        for i in 0..grid.len() {
            grid.data_mut()[i] = i as Real * 0.5 - 1.0;
        }
        let mut arr = vec![0.0f32; 12];
        copy_grid_to_array_real_f32(&grid, &mut arr, [2, 2, 3]);
        let mut grid2 = RealGrid::new(size, true);
        copy_array_to_grid_real_f32(&arr, [2, 2, 3], &mut grid2);
        assert_eq!(grid.data(), grid2.data());
        // f64 out / i32 in casts
        let mut arr64 = vec![0.0f64; 12];
        copy_grid_to_array_real_f64(&grid, &mut arr64, [2, 2, 3]);
        assert_eq!(arr64[5], grid.data()[5] as f64);
        let mut grid3 = RealGrid::new(size, true);
        copy_array_to_grid_real_i32(&vec![3i32; 12], [2, 2, 3], &mut grid3);
        assert!(grid3.data().iter().all(|v| *v == 3.0));
        // flag roundtrip
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        flags.set(1, 0, 0, TYPE_OBSTACLE);
        let mut iarr = vec![0i32; 12];
        copy_grid_to_array_flag_i32(&flags, &mut iarr, [2, 2, 3]);
        assert_eq!(iarr[1], TYPE_OBSTACLE);
        let mut flags2 = FlagGrid::flag_new(size, true);
        copy_array_to_grid_flag_i32(&iarr, [2, 2, 3], &mut flags2);
        assert_eq!(flags.data(), flags2.data());
        // mismatch panics (dims order and size)
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = RealGrid::new(size, true);
            copy_array_to_grid_real_f32(&arr, [3, 2, 2], &mut g);
        }));
        assert!(r.is_err());
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = RealGrid::new(size, true);
            copy_array_to_grid_real_f32(&arr[..5], [2, 2, 3], &mut g);
        }));
        assert!(r.is_err());
    }

    #[test] fn vector_and_pdata_exact() {
        let size = Vec3i::new(2, 2, 1);
        let mut grid = VecGrid::new(size, true);
        for i in 0..grid.len() {
            grid.data_mut()[i] = Vec3::new(i as Real, -(i as Real), i as Real * 2.0);
        }
        let mut arr = vec![0.0f32; 12];
        copy_grid_to_array_vec3_f32(&grid, &mut arr, [1, 2, 2]);
        assert_eq!(arr[3], 1.0);
        assert_eq!(arr[4], -1.0);
        assert_eq!(arr[5], 2.0);
        let mut grid2 = VecGrid::new(size, true);
        copy_array_to_grid_vec3_f32(&arr, [1, 2, 2], &mut grid2);
        assert_eq!(grid.data(), grid2.data());
        // pdata
        let pd = PdataReal::from_data(vec![1.0, 2.0, 3.0]);
        let mut rout = vec![0.0f32; 3];
        copy_pdata_to_array_real(&pd, &mut rout);
        assert_eq!(rout, vec![1.0, 2.0, 3.0]);
        let mut out = vec![0.0f32; 3];
        let mut pdv = PdataVec3::from_data(vec![Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0)]);
        let mut flat = vec![0.0f32; 6];
        copy_pdata_to_array_vec3(&pdv, &mut flat);
        assert_eq!(flat, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        copy_array_to_pdata_vec3(&flat, &mut pdv);
        assert_eq!(pdv.data[1], Vec3::new(4.0, 5.0, 6.0));
        let mut pdi = PdataInt::from_data(vec![7, 8]);
        let mut iout = vec![0i32; 2];
        copy_pdata_to_array_int(&pdi, &mut iout);
        assert_eq!(iout, vec![7, 8]);
        copy_array_to_pdata_int(&[9, 10], &mut pdi);
        assert_eq!(pdi.data, vec![9, 10]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut pd3 = PdataReal::from_data(vec![1.0]);
            copy_array_to_pdata_real(&[1.0, 2.0], &mut pd3);
        }));
        assert!(r.is_err());
    }
}
