//! Port of upstream source/fluidsolver.h + fluidsolver.cpp.
//! Deviations: no PbClass/Python layer (create() deferred to the
//! pwrapper phase; a stub returns Err). Grids in this port own their
//! buffers (Grid<T>), so the solver temp-grid pool (GridStorage) exists
//! for parity with upstream getGridPointer/freeGridPointer semantics:
//! get returns a reused zeroed buffer slice, release() returns it to the
//! stack top (upstream pointer-rewrite on swap is unnecessary here since
//! Grid::swap exchanges owned Vec buffers). PYTHON-exposed fields
//! (timestep/timeTotal/frame/cfl/...) are plain pub fields.

use crate::general::{self, Error};
use crate::vector4d::Vec4;
use crate::vectorbase::{Real, Vec3, Vec3i, VECTOR_EPSILON};

/// Upstream FluidSolver::GridStorage (stack of reusable grid buffers).
#[derive(Debug, Default)]
pub struct GridStorage<T> {
    pub grids: Vec<Vec<T>>,
    pub used: usize,
}
impl<T: Clone + Default> GridStorage<T> {
    /// Upstream get(size): reuse buffer at stack position used, else allocate.
    pub fn get(&mut self, size: Vec3i) -> Result<&mut [T], Error> {
        if self.grids.len() <= self.used {
            let n = (size.x.max(0) as usize) * (size.y.max(0) as usize) * (size.z.max(0) as usize);
            crate::deb_msg!(3, "FluidSolver::GridStorage::get Allocating new {},{},{} ", size.x, size.y, size.z);
            self.grids.push(vec![T::default(); n]);
        }
        if self.used > 200 {
            return Err(Error::new("too many temp grids used -- are they released properly ?"));
        }
        let idx = self.used;
        self.used += 1;
        Ok(&mut self.grids[idx])
    }
    /// Upstream release(ptr): pop the stack (pointer rewrite not needed here).
    pub fn release(&mut self) -> Result<(), Error> {
        if self.used == 0 {
            return Err(Error::new("temp grid inconsistency"));
        }
        self.used -= 1;
        Ok(())
    }
    /// Upstream free(): drop all cached buffers; error while still in use.
    pub fn free(&mut self) -> Result<(), Error> {
        if self.used != 0 {
            return Err(Error::new("can't clean grid cache, some grids are still in use"));
        }
        self.grids.clear();
        Ok(())
    }
    pub fn used_count(&self) -> usize { self.used }
    pub fn cached_count(&self) -> usize { self.grids.len() }
}

/// Upstream class FluidSolver (PYTHON name=Solver).
pub struct FluidSolver {
    // PYTHON(name=timestep)
    pub dt: Real,
    // PYTHON(name=timeTotal)
    pub time_total: Real,
    // PYTHON(name=frame)
    pub frame: i32,
    // PYTHON(name=cfl)
    pub cfl: Real,
    // PYTHON(name=timestepMin)
    pub dt_min: Real,
    // PYTHON(name=timestepMax)
    pub dt_max: Real,
    // PYTHON(name=frameLength)
    pub frame_length: Real,
    // PYTHON(name=timePerFrame)
    pub time_per_frame: Real,
    grid_size: Vec3i,
    dim: i32,
    fourth_dim: i32,
    lock_dt: bool,
    name: String,
    grids_int: GridStorage<i32>,
    grids_real: GridStorage<Real>,
    grids_vec: GridStorage<Vec3>,
    grids_vec4: GridStorage<Vec4>,
    grids4d_int: GridStorage<i32>,
    grids4d_real: GridStorage<Real>,
    grids4d_vec: GridStorage<Vec3>,
    grids4d_vec4: GridStorage<Vec4>,
}
impl FluidSolver {
    /// Upstream FluidSolver(gridSize, dim=3, fourthDim=-1) with its checks.
    pub fn new(grid_size: Vec3i, dim: i32, fourth_dim: i32) -> Result<Self, Error> {
        if dim == 4 && fourth_dim > 0 {
            return Err(Error::new("Don't create 4D solvers, use 3D with fourth-dim parameter >0 instead."));
        }
        if dim != 2 && dim != 3 {
            return Err(Error::new("Only 2D and 3D solvers allowed."));
        }
        if dim == 2 && grid_size.z != 1 {
            return Err(Error::new("Trying to create 2D solver with size.z != 1"));
        }
        Ok(Self {
            dt: 1.0, time_total: 0.0, frame: 0,
            cfl: 1000.0, dt_min: 1.0, dt_max: 1.0, frame_length: 1.0, time_per_frame: 0.0,
            grid_size, dim, fourth_dim, lock_dt: false, name: String::new(),
            grids_int: GridStorage::default(), grids_real: GridStorage::default(),
            grids_vec: GridStorage::default(), grids_vec4: GridStorage::default(),
            grids4d_int: GridStorage::default(), grids4d_real: GridStorage::default(),
            grids4d_vec: GridStorage::default(), grids4d_vec4: GridStorage::default(),
        })
    }
    pub fn get_grid_size(&self) -> Vec3i { self.grid_size }
    pub fn get_dt(&self) -> Real { self.dt }
    pub fn get_dx(&self) -> Real { 1.0 / self.grid_size.max() as Real }
    pub fn get_time(&self) -> Real { self.time_total }
    pub fn is_2d(&self) -> bool { self.dim == 2 }
    pub fn is_3d(&self) -> bool { self.dim == 3 }
    pub fn supports_4d(&self) -> bool { self.fourth_dim > 0 }
    pub fn get_fourth_dim(&self) -> i32 { self.fourth_dim }
    pub fn get_name(&self) -> &str { &self.name }
    pub fn set_name(&mut self, name: &str) { self.name = name.to_string(); }

    /// Upstream create(): Python object creation — deferred (pwrapper phase).
    pub fn create_py_object_stub(&self) -> Result<(), Error> {
        Err(Error::new("FluidSolver::create requires the Python bindings (deferred to the pwrapper phase)"))
    }

    // --- temp grid pool (upstream getGridPointer/freeGridPointer) ---
    pub fn get_grid_pointer_int(&mut self) -> Result<&mut [i32], Error> { self.grids_int.get(self.grid_size) }
    pub fn get_grid_pointer_real(&mut self) -> Result<&mut [Real], Error> { self.grids_real.get(self.grid_size) }
    pub fn get_grid_pointer_vec3(&mut self) -> Result<&mut [Vec3], Error> { self.grids_vec.get(self.grid_size) }
    pub fn get_grid_pointer_vec4(&mut self) -> Result<&mut [Vec4], Error> { self.grids_vec4.get(self.grid_size) }
    pub fn free_grid_pointer_int(&mut self) -> Result<(), Error> { self.grids_int.release() }
    pub fn free_grid_pointer_real(&mut self) -> Result<(), Error> { self.grids_real.release() }
    pub fn free_grid_pointer_vec3(&mut self) -> Result<(), Error> { self.grids_vec.release() }
    pub fn free_grid_pointer_vec4(&mut self) -> Result<(), Error> { self.grids_vec4.release() }

    fn grid4d_size(&self) -> Vec3i {
        // Upstream 1d-length hack: Vec3i(sx*sy, sz, fourthDim)
        Vec3i::new(self.grid_size.x * self.grid_size.y, self.grid_size.z, self.fourth_dim)
    }
    pub fn get_grid4d_pointer_int(&mut self) -> Result<&mut [i32], Error> { let s = self.grid4d_size(); self.grids4d_int.get(s) }
    pub fn get_grid4d_pointer_real(&mut self) -> Result<&mut [Real], Error> { let s = self.grid4d_size(); self.grids4d_real.get(s) }
    pub fn get_grid4d_pointer_vec3(&mut self) -> Result<&mut [Vec3], Error> { let s = self.grid4d_size(); self.grids4d_vec.get(s) }
    pub fn get_grid4d_pointer_vec4(&mut self) -> Result<&mut [Vec4], Error> { let s = self.grid4d_size(); self.grids4d_vec4.get(s) }
    pub fn free_grid4d_pointer_int(&mut self) -> Result<(), Error> { self.grids4d_int.release() }
    pub fn free_grid4d_pointer_real(&mut self) -> Result<(), Error> { self.grids4d_real.release() }
    pub fn free_grid4d_pointer_vec3(&mut self) -> Result<(), Error> { self.grids4d_vec.release() }
    pub fn free_grid4d_pointer_vec4(&mut self) -> Result<(), Error> { self.grids4d_vec4.release() }

    /// Upstream step(): advance one timestep, roll frame at frameLength.
    pub fn step(&mut self) {
        self.time_per_frame += self.dt;
        self.time_total += self.dt;
        if self.time_per_frame + VECTOR_EPSILON > self.frame_length {
            self.frame += 1;
            self.time_total = self.frame as Real * self.frame_length;
            self.time_per_frame = 0.0;
            self.lock_dt = false;
        }
        general::update_qt_gui(true, self.frame, self.time_total, "FluidSolver::step");
    }

    /// Upstream printMemInfo (returns the string instead of printf).
    pub fn print_mem_info(&self) -> String {
        let mut msg = format!("Allocated grids: int {}/{}, ", self.grids_int.used, self.grids_int.grids.len());
        msg += &format!("                 real {}/{}, ", self.grids_real.used, self.grids_real.grids.len());
        msg += &format!("                 vec3 {}/{}. ", self.grids_vec.used, self.grids_vec.grids.len());
        msg += &format!("                 vec4 {}/{}. ", self.grids_vec4.used, self.grids_vec4.grids.len());
        if self.supports_4d() {
            msg += &format!("Allocated 4d grids: int {}/{}, ", self.grids4d_int.used, self.grids4d_int.grids.len());
            msg += &format!("                    real {}/{}, ", self.grids4d_real.used, self.grids4d_real.grids.len());
            msg += &format!("                    vec3 {}/{}. ", self.grids4d_vec.used, self.grids4d_vec.grids.len());
            msg += &format!("                    vec4 {}/{}. ", self.grids4d_vec4.used, self.grids4d_vec4.grids.len());
        }
        msg
    }

    /// Upstream adaptTimestep(maxVel) (maxVel unscaled by dt).
    pub fn adapt_timestep(&mut self, max_vel: Real) -> Result<(), Error> {
        let mvt = max_vel * self.dt;
        if !self.lock_dt {
            self.dt = (self.dt * (self.cfl / (mvt + 1e-05))).min(self.dt_max).max(self.dt_min);
            if self.time_per_frame + self.dt * 1.05 > self.frame_length {
                self.dt = (self.frame_length - self.time_per_frame) + 1e-04;
            } else if self.time_per_frame + self.dt + self.dt_min > self.frame_length || self.time_per_frame + self.dt * 1.25 > self.frame_length {
                self.dt = (self.frame_length - self.time_per_frame + 1e-04) * 0.5;
                self.lock_dt = true;
            }
        }
        crate::deb_msg!(2, "Frame {}, max vel per step: {} , dt: {}, frame time {}/{}; lock:{}", self.frame, mvt, self.dt, self.time_per_frame, self.frame_length, self.lock_dt);
        if !(self.dt > self.dt_min / 2.0) {
            return Err(Error::new("Invalid dt encountered! Shouldnt happen..."));
        }
        Ok(())
    }
}

/// Upstream mantaMsg(out, level=1).
pub fn manta_msg(out: &str, level: i32) {
    crate::deb_msg!(level, "{}", out);
}
/// Upstream printBuildInfo().
pub fn print_build_info() -> String {
    let info = general::build_info_string();
    crate::deb_msg!(1, "Build info: {} ", info);
    info
}
/// Upstream setDebugLevel(level=1).
pub fn set_debug_level(level: i32) {
    general::set_debug_level(level);
}
/// Upstream assertNumpy() (this build has no numpy, as default upstream).
pub fn assert_numpy() -> Result<(), Error> {
    Err(Error::new("This scene requires numpy support. Enable compilation in cmake with \"-DNUMPY=1\" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn ctor_validation() {
        assert!(FluidSolver::new(Vec3i::new(8, 8, 8), 4, 3).is_err());
        assert!(FluidSolver::new(Vec3i::new(8, 8, 8), 5, -1).is_err());
        assert!(FluidSolver::new(Vec3i::new(8, 8, 8), 4, -1).is_err());
        assert!(FluidSolver::new(Vec3i::new(8, 8, 4), 2, -1).is_err());
        let s = FluidSolver::new(Vec3i::new(16, 8, 4), 3, -1).unwrap();
        assert_eq!(s.get_dt(), 1.0);
        assert_eq!(s.get_dx(), 1.0 / 16.0);
        assert!(s.is_3d() && !s.is_2d() && !s.supports_4d());
        let s2 = FluidSolver::new(Vec3i::new(16, 8, 1), 2, -1).unwrap();
        assert!(s2.is_2d());
        let s4 = FluidSolver::new(Vec3i::new(8, 8, 8), 3, 5).unwrap();
        assert!(s4.supports_4d() && s4.get_fourth_dim() == 5);
        assert!(s.create_py_object_stub().is_err());
        assert!(assert_numpy().is_err());
        assert!(print_build_info().contains("fp1"));
    }
    #[test] fn step_frames() {
        let mut s = FluidSolver::new(Vec3i::new(8, 8, 8), 3, -1).unwrap();
        s.dt = 0.3; s.frame_length = 0.5;
        s.step();
        assert_eq!(s.frame, 0);
        assert!((s.time_total - 0.3).abs() < 1e-6);
        s.step();
        assert_eq!(s.frame, 1);
        assert!((s.time_total - 0.5).abs() < 1e-6);
        assert_eq!(s.time_per_frame, 0.0);
    }
    #[test] fn adapt_dt() {
        let mut s = FluidSolver::new(Vec3i::new(8, 8, 8), 3, -1).unwrap();
        s.dt_min = 0.01; s.dt_max = 2.0; s.frame_length = 10.0; s.cfl = 0.1;
        s.adapt_timestep(10.0).unwrap(); // mvt=10, dt -> 1*0.1/10=0.01 clamped to dt_min
        assert!((s.dt - 0.01).abs() < 1e-9, "{}", s.dt);
        let mut s2 = FluidSolver::new(Vec3i::new(8, 8, 8), 3, -1).unwrap();
        s2.adapt_timestep(0.0).unwrap(); // near frame end: dt = frameLength + eps
        assert!((s2.dt - 1.0001).abs() < 1e-6, "{}", s2.dt);
    }
    #[test] fn storage_pool() {
        let mut s = FluidSolver::new(Vec3i::new(4, 3, 2), 3, 3).unwrap();
        {
            let g = s.get_grid_pointer_real().unwrap();
            assert_eq!(g.len(), 24);
            g[0] = 5.0;
        }
        assert_eq!(s.grids_real.used_count(), 1);
        assert!(s.grids_real.free().is_err()); // still in use
        s.free_grid_pointer_real().unwrap();
        {
            let g = s.get_grid_pointer_real().unwrap(); // reused buffer, contents kept
            assert_eq!(g[0], 5.0);
        }
        s.free_grid_pointer_real().unwrap();
        assert!(s.free_grid_pointer_real().is_err()); // inconsistency
        s.grids_real.free().unwrap();
        assert_eq!(s.grids_real.cached_count(), 0);
        let g4 = s.get_grid4d_pointer_real().unwrap();
        assert_eq!(g4.len(), (4 * 3) * 2 * 3);
        s.free_grid4d_pointer_real().unwrap();
        assert!(s.print_mem_info().contains("real"));
        // >200 live grids -> error (upstream)
        let mut err = false;
        for _ in 0..205 {
            match s.get_grid_pointer_int() {
                Ok(_) => {}
                Err(_) => { err = true; break; }
            }
        }
        assert!(err);
    }
}